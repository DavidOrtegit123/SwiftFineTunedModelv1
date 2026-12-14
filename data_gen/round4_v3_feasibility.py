"""Round 4 §2 offline v3 training-supply feasibility audit, sampling, and token/weighting analysis.

Strictly $0 offline, read-only on all historical inputs and `configs/round4_split_manifest.json`:
1. Binds both 794-row local v3 files (`r3_deepseek_sft.jsonl`, `r3_deepseek_rl.jsonl`) and all
   three public evaluation files to their frozen manifest hashes (never edits the manifest).
2. Audits paired fields, teacher/model provenance, and repair/verification flags against
   `r3_raw_state.jsonl` and `r3_report.json`.
3. Reproduces Astra's screening table (186 -> 182 -> 100 families; 491/303 -> 479/300 -> 295/37)
   using `Implement this function` fence extraction for `algo_unit` without modifying pinned
   `round4_quality_gate.py`.
4. Refines coverage checks: compares SFT view, RL view, and joined records against all 3 public
   eval files AND all 438 Round 4 rows (including blocked families), inspects mixed-track and
   large clusters, and flags missing lineage.
5. Provides a separate read-only checker for full historical v3 exports (`sft_train.jsonl`,
   `sft_val.jsonl`, `rl_problems.jsonl`, `round3_data_report.json`) handling weighted and
   derived copies. This diagnostic scan cannot establish independence.
6. Selects deterministic per-track review samples in ascending SHA-256 order of
   `r4-v3-feasibility-v1|<canonical_family_id>`.
7. Pins the local `checkpoints/release/bf16` tokenizer and chat template, reproduces the exact
   332-row token counts (152,285 total / 79,159 supervised), and computes weighting scenarios.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

from data_gen.dedup import (
    CorpusDedupIndex,
    HeldOutDedup,
    file_sha256,
    fingerprint_record,
)
from data_gen.round4_lineage import _read_jsonl
from data_gen.round4_quality import ROOT
from data_gen.round4_quality_gate import (
    check_parsed_task,
    extract_sections_from_user_prompt,
)
from data_gen.round4_split import (
    DEFAULT_PRIOR_V3_FILES,
    DEFAULT_PUBLIC_EVAL_FILES,
    cluster_candidate_families,
    compute_manifest_hash,
)
from data_gen.round4_training_decision import validate_training_supply_decision

MANIFEST_PATH = ROOT / "configs/round4_split_manifest.json"
V3_DIR = ROOT / "data/synth/round3"
V3_SFT_PATH = DEFAULT_PRIOR_V3_FILES["v3_deepseek_sft"]
V3_RL_PATH = DEFAULT_PRIOR_V3_FILES["v3_deepseek_rl"]
V3_RAW_STATE_PATH = V3_DIR / "r3_raw_state.jsonl"
V3_REPORT_PATH = V3_DIR / "r3_report.json"

LOCAL_TOKENIZER_DIR = ROOT / "checkpoints/release/bf16"
SAMPLE_SALT = "r4-v3-feasibility-v1|"

_ALGO_FUNC_FENCE_RE = re.compile(
    r"Implement this function:\s*```(?:swift)?[^\n]*\n(.*?)```",
    re.S | re.I,
)
_CTX_DECL_FENCE_RE = re.compile(
    r"Implement this declaration:\s*```(?:swift)?[^\n]*\n(.*?)```",
    re.S | re.I,
)


def extract_v3_sections(user_prompt: str, track: str, rl_context: str = "") -> tuple[str, str, str]:
    """Extract (task, context, entrypoint) from a Round 3 user prompt without editing pinned v1 gate."""
    task, ctx_from_prompt, entry = extract_sections_from_user_prompt(user_prompt, track)
    if track == "algo_unit":
        m = _ALGO_FUNC_FENCE_RE.search(user_prompt or "")
        if m:
            entry = m.group(1).strip()
        ctx = "NONE"
    else:
        if not entry:
            m = _CTX_DECL_FENCE_RE.search(user_prompt or "")
            if m:
                entry = m.group(1).strip()
        ctx = rl_context if (rl_context and rl_context.strip()) else ctx_from_prompt
    return task, ctx, entry


def check_v3_joined_static_gate(joined_row: dict[str, Any]):
    """Run the pinned Round 4 static quality gate on a joined v3 record with fixed algo fence extraction."""
    track = joined_row["track"]
    task, ctx, entry = extract_v3_sections(
        joined_row["user"], track, rl_context=joined_row.get("context", "")
    )
    return check_parsed_task(
        track=track,
        task=task,
        context=ctx,
        entrypoint=entry,
        solution=joined_row["assistant"],
        tests=joined_row["tests"],
        user_prompt=joined_row["user"],
    )


def verify_frozen_manifest_bindings(manifest_path: Path = MANIFEST_PATH) -> dict[str, Any]:
    """Read-only verification of `configs/round4_split_manifest.json` and all 5 pinned reference files."""
    if not manifest_path.exists():
        raise ValueError(f"Missing frozen split manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    actual_mhash = compute_manifest_hash(manifest)
    if actual_mhash != manifest.get("manifest_hash"):
        raise ValueError(f"Frozen manifest hash mismatch: {actual_mhash} != {manifest.get('manifest_hash')}")
    if not manifest.get("rules_frozen") or manifest.get("families_frozen"):
        raise ValueError("Unexpected frozen manifest state")
    if not manifest.get("sealed_guard", {}).get("sealed_eval_locked"):
        raise ValueError("Sealed guard must remain locked")

    bindings: dict[str, dict[str, Any]] = {}
    for group_name in ("public_eval", "prior_v3"):
        for name, spec in sorted(manifest["reference_corpora"][group_name].items()):
            p = ROOT / spec["path"]
            if not p.exists():
                raise ValueError(f"Missing pinned reference file {name}: {p}")
            sha = file_sha256(p)
            rows = _read_jsonl(p)
            if sha != spec["sha256"] or len(rows) != spec["rows"]:
                raise ValueError(
                    f"Pinned reference mismatch for {name}: "
                    f"sha={sha} vs {spec['sha256']}, rows={len(rows)} vs {spec['rows']}"
                )
            bindings[name] = {"group": group_name, "path": spec["path"], "rows": len(rows), "sha256": sha}

    return {
        "manifest_path": str(manifest_path.relative_to(ROOT)),
        "manifest_hash": actual_mhash,
        "rules_frozen": bool(manifest["rules_frozen"]),
        "families_frozen": bool(manifest["families_frozen"]),
        "sealed_eval_locked": bool(manifest["sealed_guard"]["sealed_eval_locked"]),
        "bindings": bindings,
    }


def _check_view_against_public(dedup: HeldOutDedup, records: list[dict[str, Any]], mode: str) -> dict[str, str]:
    """Check a specific view (sft, rl, or joined) against all three public eval files."""
    hits: dict[str, str] = {}
    for r in records:
        rid = r["id"]
        if mode == "sft":
            contam, reason = dedup.check(r["user"], r["assistant"])
        elif mode == "rl":
            code = "\n".join(x for x in (r.get("context", ""), r.get("tests", "")) if x)
            contam, reason = dedup.check(r["user"], code)
        elif mode == "joined":
            code = "\n".join(x for x in (r.get("assistant", ""), r.get("context", ""), r.get("tests", "")) if x)
            contam, reason = dedup.check(r["user"], code)
        else:
            raise ValueError(f"Unknown view mode: {mode}")
        if contam:
            hits[rid] = reason
    return hits


def _check_v3_against_round4(
    v3_records: list[dict[str, Any]],
    r4_records: list[dict[str, Any]],
) -> dict[str, list[dict[str, str]]]:
    """Check v3 records against all 438 Round 4 rows (including blocked families) via CorpusDedupIndex."""
    r4_idx = CorpusDedupIndex()
    r4_meta: list[dict[str, str]] = []
    for r in r4_records:
        r4_idx.add_record(r, label=r["id"])
        r4_meta.append({
            "r4_id": r["id"],
            "r4_family_id": str(r.get("family_id", "")),
            "r4_track": str(r.get("track", "")),
        })

    hits: dict[str, list[dict[str, str]]] = {}
    for r in v3_records:
        fp = fingerprint_record(r)
        matches = r4_idx.find_matches(fp)
        if matches:
            hits[r["id"]] = [
                {**r4_meta[idx], "reason": reason}
                for idx, reason in matches
            ]
    return hits


def audit_local_v3_coverage(
    *,
    r4_sft_rows: list[dict[str, Any]] | None = None,
    r4_rl_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Full Step 2 offline audit of local 794-row v3 files, provenance, screening, and overlaps."""
    manifest_info = verify_frozen_manifest_bindings()
    sft_rows = _read_jsonl(V3_SFT_PATH)
    rl_rows = _read_jsonl(V3_RL_PATH)
    raw_state_rows = _read_jsonl(V3_RAW_STATE_PATH) if V3_RAW_STATE_PATH.exists() else []
    r3_report = json.loads(V3_REPORT_PATH.read_text(encoding="utf-8")) if V3_REPORT_PATH.exists() else {}

    if r4_sft_rows is None or r4_rl_rows is None:
        bound = validate_training_supply_decision(check_overlaps=False)
        r4_sft_rows = bound["all_sft_rows"]
        r4_rl_rows = bound["all_rl_rows"]

    # 1. Pair and field consistency check
    sft_by_id = {r["id"]: r for r in sft_rows}
    rl_by_id = {r["id"]: r for r in rl_rows}
    if len(sft_by_id) != 794 or len(rl_by_id) != 794 or set(sft_by_id) != set(rl_by_id):
        raise ValueError("Local v3 SFT and RL files do not share exact 794 unique IDs")

    field_mismatches: list[str] = []
    joined_rows: list[dict[str, Any]] = []
    for rid in sorted(sft_by_id):
        sr = sft_by_id[rid]
        rr = rl_by_id[rid]
        for k in ("source", "category", "system", "user"):
            if sr.get(k) != rr.get(k):
                field_mismatches.append(f"{rid}:{k}")
        expected_track = "context_unit" if sr["source"] == "r3_deepseek_context_unit" else "algo_unit"
        if rr.get("track") != expected_track:
            field_mismatches.append(f"{rid}:track")
        if expected_track == "context_unit" and not (rr.get("context") or "").strip():
            field_mismatches.append(f"{rid}:empty_context")
        if expected_track == "algo_unit" and (rr.get("context") or "").strip():
            field_mismatches.append(f"{rid}:unexpected_algo_context")
        if not (sr.get("assistant") or "").strip() or not (rr.get("tests") or "").strip():
            field_mismatches.append(f"{rid}:empty_code_or_tests")
        joined_rows.append({
            "id": rid,
            "source": sr["source"],
            "track": rr["track"],
            "category": sr["category"],
            "difficulty": sr.get("difficulty"),
            "teacher": sr.get("teacher"),
            "verified": sr.get("verified"),
            "kind": rr.get("kind"),
            "system": sr["system"],
            "user": sr["user"],
            "assistant": sr["assistant"],
            "context": rr.get("context", ""),
            "tests": rr.get("tests", ""),
            "pass_marker": rr.get("pass_marker", ""),
        })

    # 2. Provenance audit against r3_raw_state.jsonl and r3_report.json
    state_by_id = {r["seed_id"]: r for r in raw_state_rows}
    pass_state_ids = {r["seed_id"] for r in raw_state_rows if r.get("status") == "pass"}
    state_match_count = len(set(sft_by_id) & pass_state_ids)
    teacher_sft_counts = Counter(r.get("teacher") for r in joined_rows)
    state_model_counts = Counter(state_by_id[rid].get("model") for rid in sft_by_id if rid in state_by_id)
    teacher_vs_state_mismatches = [
        {
            "id": rid,
            "track": sft_by_id[rid]["source"],
            "sft_teacher": sft_by_id[rid].get("teacher"),
            "state_model": state_by_id[rid].get("model"),
        }
        for rid in sorted(sft_by_id)
        if rid in state_by_id and sft_by_id[rid].get("teacher") != state_by_id[rid].get("model")
    ]
    repaired_ids = sorted(
        rid for rid in sft_by_id if rid in state_by_id and bool(state_by_id[rid].get("repaired"))
    )
    repaired_by_track = Counter(
        rl_by_id[rid]["track"] for rid in repaired_ids
    )
    verified_counts = Counter(r.get("verified") for r in joined_rows)

    missing_lineage_fields = {
        key: sum(1 for r in joined_rows if key not in r or r.get(key) is None)
        for key in ("root_id", "family_id", "independently_verified", "repaired", "train_only")
    }

    provenance = {
        "raw_state_path": str(V3_RAW_STATE_PATH.relative_to(ROOT)),
        "raw_state_sha256": file_sha256(V3_RAW_STATE_PATH) if V3_RAW_STATE_PATH.exists() else None,
        "raw_state_total_rows": len(raw_state_rows),
        "raw_state_pass_match_count": state_match_count,
        "r3_report_models": r3_report.get("models", {}),
        "sft_teacher_counts": dict(teacher_sft_counts),
        "raw_state_model_counts": dict(state_model_counts),
        "teacher_vs_state_model_mismatches": len(teacher_vs_state_mismatches),
        "teacher_vs_report_algo_note": (
            "r3_report.json lists algo=deepseek-flash, whereas both r3_deepseek_sft.jsonl (teacher) "
            "and r3_raw_state.jsonl (model) record deepseek-v4-pro on early/all algo rows — exact counts reported."
        ),
        "sft_teacher_by_track": {
            track: dict(Counter(r.get("teacher") for r in joined_rows if r["track"] == track))
            for track in ("algo_unit", "context_unit")
        },
        "state_model_by_track": {
            track: dict(Counter(state_by_id[r["id"]].get("model") for r in joined_rows if r["track"] == track and r["id"] in state_by_id))
            for track in ("algo_unit", "context_unit")
        },
        "verified_field_counts": dict(verified_counts),
        "repaired_in_raw_state_count": len(repaired_ids),
        "repaired_by_track": dict(repaired_by_track),
        "repaired_ids_set": set(repaired_ids),
        "blind_verified_count": 0,
        "missing_lineage_fields_in_exports": missing_lineage_fields,
        "paired_field_mismatches": field_mismatches,
    }

    # 3. Public-eval checks across all 3 views (SFT, RL, joined)
    dedup = HeldOutDedup()
    pub_sft_hits = _check_view_against_public(dedup, sft_rows, "sft")
    pub_rl_hits = _check_view_against_public(dedup, rl_rows, "rl")
    pub_joined_hits = _check_view_against_public(dedup, joined_rows, "joined")
    pub_union_ids = set(pub_sft_hits) | set(pub_rl_hits) | set(pub_joined_hits)

    # 4. Round 4 overlap checks (all 438 rows including blocked families) across SFT, RL, and joined views
    r4_joined_rows: list[dict[str, Any]] = []
    r4_rl_by_id = {r["id"]: r for r in r4_rl_rows}
    for sr in r4_sft_rows:
        rr = r4_rl_by_id.get(sr["id"], {})
        r4_joined_rows.append({
            **sr,
            "context": sr.get("context", rr.get("context", "")),
            "tests": sr.get("tests", rr.get("tests", "")),
        })
    r4_sft_hits = _check_v3_against_round4(sft_rows, r4_sft_rows)
    r4_rl_hits = _check_v3_against_round4(rl_rows, r4_rl_rows)
    r4_joined_hits = _check_v3_against_round4(joined_rows, r4_joined_rows)
    r4_union_ids = set(r4_sft_hits) | set(r4_rl_hits) | set(r4_joined_hits)

    # 5. Cluster joined v3 rows using default content thresholds
    families = cluster_candidate_families(joined_rows)

    # Static gate per row
    gate_by_id: dict[str, dict[str, Any]] = {}
    for r in joined_rows:
        res = check_v3_joined_static_gate(r)
        gate_by_id[r["id"]] = {
            "status": res.status,
            "defect_classes": res.defect_classes,
            "reject_reasons": res.reject_reasons,
            "review_reasons": res.review_reasons,
        }

    # Reproduce Astra's exact 3-row screening table
    def _count_rows(fams: list[dict[str, Any]]) -> dict[str, int]:
        algo = sum(1 for f in fams for m in f["members"] if m["track"] == "algo_unit")
        ctx = sum(1 for f in fams for m in f["members"] if m["track"] == "context_unit")
        algo_f = sum(1 for f in fams if f["track"] == "algo_unit")
        ctx_f = sum(1 for f in fams if f["track"] == "context_unit")
        return {
            "families": len(fams),
            "algo_families": algo_f,
            "context_families": ctx_f,
            "algo_rows": algo,
            "context_rows": ctx,
            "total_rows": algo + ctx,
        }

    # Note: Astra's screening blocked families containing any public-eval hit on joined view
    fams_no_pub = [
        f for f in families if not any(m["id"] in pub_union_ids for m in f["members"])
    ]
    fams_all_pass_astra = [
        f for f in fams_no_pub if all(gate_by_id[m["id"]]["status"] == "pass" for m in f["members"])
    ]

    screening_table = {
        "joined_before_blocking": _count_rows(families),
        "after_blocking_public_hits": _count_rows(fams_no_pub),
        "after_requiring_all_members_static_pass": _count_rows(fams_all_pass_astra),
    }

    # 6. Refine: inspect mixed-track clusters, large clusters, Round 4 overlaps, and repaired flags
    mixed_track_families: list[dict[str, Any]] = []
    large_families: list[dict[str, Any]] = []
    r4_overlap_families: list[dict[str, Any]] = []
    repaired_families_in_all_pass: list[str] = []

    for f in families:
        mids = [m["id"] for m in f["members"]]
        tracks = sorted({m["track"] for m in f["members"]})
        if len(tracks) > 1:
            mixed_track_families.append({
                "family_id": f["family_id"],
                "assigned_track": f["track"],
                "tracks_present": tracks,
                "member_count": len(mids),
                "algo_count": sum(1 for m in f["members"] if m["track"] == "algo_unit"),
                "context_count": sum(1 for m in f["members"] if m["track"] == "context_unit"),
                "member_ids": mids,
            })
        if len(mids) >= 5:
            large_families.append({
                "family_id": f["family_id"],
                "track": f["track"],
                "tracks_present": tracks,
                "member_count": len(mids),
                "categories": sorted({m["category"] for m in f["members"]}),
                "all_static_pass": all(gate_by_id[mid]["status"] == "pass" for mid in mids),
                "has_public_hit": any(mid in pub_union_ids for mid in mids),
                "has_r4_hit": any(mid in r4_union_ids for mid in mids),
                "repaired_count": sum(1 for mid in mids if mid in provenance["repaired_ids_set"]),
            })
        if any(mid in r4_union_ids for mid in mids):
            r4_overlap_families.append({
                "family_id": f["family_id"],
                "track": f["track"],
                "member_count": len(mids),
                "matching_v3_ids": [mid for mid in mids if mid in r4_union_ids],
                "matches": {
                    mid: {
                        "sft": r4_sft_hits.get(mid, []),
                        "rl": r4_rl_hits.get(mid, []),
                        "joined": r4_joined_hits.get(mid, []),
                    }
                    for mid in mids
                    if mid in r4_union_ids
                },
            })

    mixed_fids = {x["family_id"] for x in mixed_track_families}
    r4_hit_fids = {x["family_id"] for x in r4_overlap_families}

    # Strict refined candidate families: exclude public hits, Round 4 hits, mixed-track clusters,
    # and any family with a non-pass static gate member.
    refined_candidates: list[dict[str, Any]] = []
    for f in fams_all_pass_astra:
        fid = f["family_id"]
        if fid in mixed_fids or fid in r4_hit_fids:
            continue
        if any(m["id"] in provenance["repaired_ids_set"] for m in f["members"]):
            repaired_families_in_all_pass.append(fid)
        refined_candidates.append(f)

    # Also compute strict un-repaired subset as a sensitivity count
    refined_unrepaired = [
        f for f in refined_candidates
        if not any(m["id"] in provenance["repaired_ids_set"] for m in f["members"])
    ]

    # Strip non-JSON-serializable set from provenance
    provenance_clean = {k: v for k, v in provenance.items() if k != "repaired_ids_set"}

    return {
        "manifest_bindings": manifest_info,
        "provenance": provenance_clean,
        "public_eval_overlaps": {
            "sft_view_hits": pub_sft_hits,
            "rl_view_hits": pub_rl_hits,
            "joined_view_hits": pub_joined_hits,
            "union_hit_count": len(pub_union_ids),
            "union_hit_ids": sorted(pub_union_ids),
        },
        "round4_overlaps": {
            "sft_view_hit_count": len(r4_sft_hits),
            "rl_view_hit_count": len(r4_rl_hits),
            "joined_view_hit_count": len(r4_joined_hits),
            "union_hit_count": len(r4_union_ids),
            "affected_families": r4_overlap_families,
        },
        "screening_table": screening_table,
        "mixed_track_families": mixed_track_families,
        "large_families_ge5": sorted(large_families, key=lambda x: (-x["member_count"], x["family_id"])),
        "refined_all_pass_summary": _count_rows(refined_candidates),
        "refined_all_pass_with_repaired_family_count": len(repaired_families_in_all_pass),
        "refined_unrepaired_only_summary": _count_rows(refined_unrepaired),
        "static_gate_counts_by_track": {
            track: dict(Counter(gate_by_id[r["id"]]["status"] for r in joined_rows if r["track"] == track))
            for track in ("algo_unit", "context_unit")
        },
        "all_families": families,
        "astra_all_pass_families": fams_all_pass_astra,
        "refined_candidate_families": refined_candidates,
        "gate_by_id": gate_by_id,
        "repaired_ids": repaired_ids,
    }


def audit_full_v3_historical_exports(
    export_dir: Path,
    *,
    r4_records: list[dict[str, Any]] | None = None,
    public_dedup: HeldOutDedup | None = None,
) -> dict[str, Any]:
    """Read-only check for full historical v3 train, validation, and RL exports.

    Checks `sft_train.jsonl`, `sft_val.jsonl`, `rl_problems.jsonl`, and `round3_data_report.json`.
    The scan reports observed hits only. File presence does not prove completeness,
    and separate split scans miss overlaps visible only after joining paired rows.
    """
    required_files = (
        "sft_train.jsonl",
        "sft_val.jsonl",
        "rl_problems.jsonl",
        "round3_data_report.json",
    )
    missing = [name for name in required_files if not (export_dir / name).exists()]
    present = [name for name in required_files if (export_dir / name).exists()]
    if missing:
        return {
            "status": "missing_inputs",
            "clearance_inferred": False,
            "export_dir": str(export_dir),
            "present_files": present,
            "missing_files": missing,
            "note": (
                "Full historical v3 exports (5,367 weighted SFT train, 237 SFT val, 1,184 RL problems "
                "from Colab/Drive) are absent locally. Independence from full v3 cannot be inferred "
                "from the 794-row pinned DeepSeek subset."
            ),
        }

    sft_train = _read_jsonl(export_dir / "sft_train.jsonl")
    sft_val = _read_jsonl(export_dir / "sft_val.jsonl")
    rl_probs = _read_jsonl(export_dir / "rl_problems.jsonl")
    report = json.loads((export_dir / "round3_data_report.json").read_text(encoding="utf-8"))

    dedup = public_dedup or HeldOutDedup()
    r4_idx = CorpusDedupIndex()
    r4_meta: list[dict[str, str]] = []
    for r in (r4_records or []):
        r4_idx.add_record(r, label=str(r.get("id", "")))
        r4_meta.append({"r4_id": str(r.get("id", "")), "r4_family_id": str(r.get("family_id", ""))})

    def _dedup_and_scan(rows: list[dict[str, Any]], split_name: str) -> dict[str, Any]:
        unique_keys: set[str] = set()
        weighted_copy_count = 0
        derived_copy_count = 0
        pub_hits: list[dict[str, str]] = []
        r4_hits: list[dict[str, Any]] = []
        by_source: Counter[str] = Counter()

        for idx_row, r in enumerate(rows):
            src = str(r.get("source", "unknown"))
            by_source[src] += 1
            if src == "auto_context_split" or "split" in src or "copy" in src:
                derived_copy_count += 1
            user_txt = str(r.get("user", ""))
            code_txt = "\n".join(
                str(r.get(k, "")) for k in ("assistant", "context", "tests") if r.get(k)
            )
            key = hashlib.sha256(f"{user_txt}\x00{code_txt}".encode("utf-8")).hexdigest()
            if key in unique_keys:
                weighted_copy_count += 1
                continue
            unique_keys.add(key)

            contam, reason = dedup.check(user_txt, code_txt)
            if contam:
                pub_hits.append({"row_index": str(idx_row), "source": src, "reason": reason})
            if r4_records:
                fp = fingerprint_record(r)
                matches = r4_idx.find_matches(fp)
                if matches:
                    r4_hits.append({
                        "row_index": idx_row,
                        "source": src,
                        "matches": [{**r4_meta[mi], "reason": mreason} for mi, mreason in matches],
                    })

        return {
            "split": split_name,
            "total_rows": len(rows),
            "unique_content_rows": len(unique_keys),
            "weighted_duplicate_copies": weighted_copy_count,
            "derived_copy_rows": derived_copy_count,
            "by_source": dict(by_source),
            "public_eval_hits": pub_hits,
            "round4_hits": r4_hits,
        }

    train_res = _dedup_and_scan(sft_train, "sft_train")
    val_res = _dedup_and_scan(sft_val, "sft_val")
    rl_res = _dedup_and_scan(rl_probs, "rl_problems")

    # Aggregate within-split findings. No cross-split or joined-view proof here.
    all_pub_hits = len(train_res["public_eval_hits"]) + len(val_res["public_eval_hits"]) + len(rl_res["public_eval_hits"])
    all_r4_hits = len(train_res["round4_hits"]) + len(val_res["round4_hits"]) + len(rl_res["round4_hits"])

    return {
        "status": "checked",
        "clearance_inferred": False,
        "note": "Diagnostic scan only. Full export coverage and family independence remain unverified.",
        "export_dir": str(export_dir),
        "file_sha256": {name: file_sha256(export_dir / name) for name in required_files},
        "report_counts": {
            "sft_train_rows": report.get("sft_train_rows"),
            "sft_val_rows": report.get("sft_val_rows"),
            "rl_problems_total": report.get("rl_problems_total"),
        },
        "splits": {
            "sft_train": train_res,
            "sft_val": val_res,
            "rl_problems": rl_res,
        },
        "total_public_eval_hits": all_pub_hits,
        "total_round4_hits": all_r4_hits,
    }


def select_deterministic_v3_sample(
    candidate_families: list[dict[str, Any]],
    *,
    per_track: int = 12,
    salt: str = SAMPLE_SALT,
) -> dict[str, list[dict[str, Any]]]:
    """Select up to `per_track` families per track in ascending SHA-256 order of `salt + family_id`."""
    by_track: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    for f in candidate_families:
        fid = f["family_id"]
        h = hashlib.sha256(f"{salt}{fid}".encode("utf-8")).hexdigest()
        by_track[f["track"]].append((h, f))

    sampled: dict[str, list[dict[str, Any]]] = {}
    for track in ("algo_unit", "context_unit"):
        ordered = sorted(by_track.get(track, []), key=lambda x: (x[0], x[1]["family_id"]))
        sampled[track] = [
            {
                "sample_rank": idx + 1,
                "sample_hash": h,
                "family_id": fam["family_id"],
                "track": fam["track"],
                "member_count": len(fam["members"]),
                "member_ids": sorted(m["id"] for m in fam["members"]),
                "categories": sorted({m["category"] for m in fam["members"]}),
                "family": fam,
            }
            for idx, (h, fam) in enumerate(ordered[:per_track])
        ]
    return sampled


def tokenize_v3_rows_local(
    rows: list[dict[str, Any]],
    *,
    tokenizer_dir: Path = LOCAL_TOKENIZER_DIR,
    max_seq_len: int = 2048,
) -> dict[str, Any]:
    """Pin local tokenizer + chat template, count exact total and supervised tokens with v3 masking."""
    import jinja2
    from tokenizers import Tokenizer

    tok_json = tokenizer_dir / "tokenizer.json"
    tpl_path = tokenizer_dir / "chat_template.jinja"
    tok_cfg = tokenizer_dir / "tokenizer_config.json"
    if not tok_json.exists() or not tpl_path.exists():
        raise ValueError(f"Missing local tokenizer files in {tokenizer_dir}")

    tok_sha = file_sha256(tok_json)
    tpl_sha = file_sha256(tpl_path)
    cfg_sha = file_sha256(tok_cfg) if tok_cfg.exists() else None
    tokenizer = Tokenizer.from_file(str(tok_json))
    template = jinja2.Environment(trim_blocks=False, lstrip_blocks=False).from_string(
        tpl_path.read_text(encoding="utf-8")
    )

    per_row: list[dict[str, Any]] = []
    exact_prefix_all = True
    over_max_len = 0
    under_cutoff = 0

    for r in rows:
        prompt_msgs = [
            {"role": "system", "content": r["system"]},
            {"role": "user", "content": r["user"]},
        ]
        full_msgs = prompt_msgs + [{"role": "assistant", "content": r["assistant"]}]
        prompt_str = template.render(messages=prompt_msgs, add_generation_prompt=True, tools=None)
        full_str = template.render(messages=full_msgs, add_generation_prompt=False, tools=None)

        p_ids = tokenizer.encode(prompt_str, add_special_tokens=False).ids
        f_ids = tokenizer.encode(full_str, add_special_tokens=False).ids
        is_prefix = f_ids[: len(p_ids)] == p_ids
        if not is_prefix:
            exact_prefix_all = False
        if len(f_ids) > max_seq_len:
            over_max_len += 1
        if len(f_ids) <= len(p_ids) + 4:
            under_cutoff += 1
        sup_tokens = len(f_ids) - len(p_ids)
        per_row.append({
            "id": r["id"],
            "track": r["track"],
            "category": r["category"],
            "total_tokens": len(f_ids),
            "prompt_tokens": len(p_ids),
            "supervised_tokens": sup_tokens,
            "is_exact_prefix": is_prefix,
        })

    total_tokens = sum(x["total_tokens"] for x in per_row)
    sup_total = sum(x["supervised_tokens"] for x in per_row)
    sup_ctx = sum(x["supervised_tokens"] for x in per_row if x["track"] == "context_unit")
    sup_algo = sum(x["supervised_tokens"] for x in per_row if x["track"] == "algo_unit")
    tot_ctx = sum(x["total_tokens"] for x in per_row if x["track"] == "context_unit")
    tot_algo = sum(x["total_tokens"] for x in per_row if x["track"] == "algo_unit")

    return {
        "tokenizer_dir": str(tokenizer_dir.relative_to(ROOT)),
        "tokenizer_json_sha256": tok_sha,
        "chat_template_sha256": tpl_sha,
        "tokenizer_config_sha256": cfg_sha,
        "thinking": "off",
        "max_seq_len": max_seq_len,
        "row_count": len(per_row),
        "exact_prefix_all": exact_prefix_all,
        "over_max_len_count": over_max_len,
        "under_response_cutoff_count": under_cutoff,
        "total_tokens": total_tokens,
        "supervised_tokens": sup_total,
        "context_total_tokens": tot_ctx,
        "algo_total_tokens": tot_algo,
        "context_supervised_tokens": sup_ctx,
        "algo_supervised_tokens": sup_algo,
        "context_supervised_share": round(sup_ctx / max(1, sup_total), 6),
        "per_row": per_row,
    }


def compute_weighting_scenarios(
    families: list[dict[str, Any]],
    tok_by_id: dict[str, dict[str, Any]],
    *,
    max_reuse_cap: int = 3,
    target_ctx_share: float = 0.5,
) -> dict[str, Any]:
    """Compare uniform family weighting, original v3 weights (1x algo / 2x ctx), and targeted bounded weighting."""
    if not families:
        return {"family_count": 0, "scenarios": {}}

    fam_stats: list[dict[str, Any]] = []
    for f in families:
        mids = [m["id"] for m in f["members"]]
        sup = sum(tok_by_id[mid]["supervised_tokens"] for mid in mids)
        tot = sum(tok_by_id[mid]["total_tokens"] for mid in mids)
        fam_stats.append({
            "family_id": f["family_id"],
            "track": f["track"],
            "categories": sorted({m["category"] for m in f["members"]}),
            "member_count": len(mids),
            "avg_sup_per_member": sup / len(mids),
            "avg_tot_per_member": tot / len(mids),
            "sum_sup_all_members": sup,
            "sum_tot_all_members": tot,
        })

    def _summarize_weights(name: str, fam_weights_rows: dict[str, float], desc: str) -> dict[str, Any]:
        # fam_weights_rows[fid] = total effective row weight contributed by family fid
        w_sup_by_fam: dict[str, float] = {}
        total_sup = 0.0
        total_tot = 0.0
        ctx_sup = 0.0
        algo_sup = 0.0
        max_row_repeat = 0.0
        cats_algo: set[str] = set()
        cats_ctx: set[str] = set()

        for fs in fam_stats:
            fid = fs["family_id"]
            w_rows = fam_weights_rows[fid]
            if w_rows <= 0:
                continue
            sup_c = w_rows * fs["avg_sup_per_member"]
            tot_c = w_rows * fs["avg_tot_per_member"]
            w_sup_by_fam[fid] = sup_c
            total_sup += sup_c
            total_tot += tot_c
            if fs["track"] == "context_unit":
                ctx_sup += sup_c
                cats_ctx.update(fs["categories"])
            else:
                algo_sup += sup_c
                cats_algo.update(fs["categories"])
            max_row_repeat = max(max_row_repeat, w_rows / fs["member_count"])

        weights = list(w_sup_by_fam.values())
        sum_w = sum(weights)
        sum_w2 = sum(w * w for w in weights)
        n_eff = (sum_w * sum_w / sum_w2) if sum_w2 > 0 else 0.0
        top1_share = max(weights) / sum_w if sum_w > 0 else 0.0
        top5_share = sum(sorted(weights, reverse=True)[:5]) / sum_w if sum_w > 0 else 0.0
        return {
            "name": name,
            "description": desc,
            "total_tokens": round(total_tot, 1),
            "supervised_tokens": round(total_sup, 1),
            "context_supervised_tokens": round(ctx_sup, 1),
            "algo_supervised_tokens": round(algo_sup, 1),
            "context_supervised_share": round(ctx_sup / max(1e-9, total_sup), 4),
            "effective_family_count_neff": round(n_eff, 2),
            "raw_family_count": len(weights),
            "top1_family_token_share": round(top1_share, 4),
            "top5_family_token_share": round(top5_share, 4),
            "max_member_repeat_factor": round(max_row_repeat, 2),
            "algo_categories_covered": len(cats_algo),
            "context_categories_covered": len(cats_ctx),
        }

    # Scenario 1: Original v3 source weighting (1x algo rows, 2x context rows; unweighted across family size!)
    w_orig = {
        fs["family_id"]: float(fs["member_count"] * (2 if fs["track"] == "context_unit" else 1))
        for fs in fam_stats
    }

    # Scenario 2: Uniform family weighting (1 row per family, cap=1)
    w_unif = {fs["family_id"]: 1.0 for fs in fam_stats}

    # Scenario 3: Targeted weighting with bounded reuse (up to `max_reuse_cap` per member, targeting
    # `target_ctx_share` supervised tokens on context families while capping each family to 1x-cap)
    algo_fams = [fs for fs in fam_stats if fs["track"] == "algo_unit"]
    ctx_fams = [fs for fs in fam_stats if fs["track"] == "context_unit"]
    algo_base_sup = sum(fs["avg_sup_per_member"] for fs in algo_fams)
    ctx_base_sup = sum(fs["avg_sup_per_member"] for fs in ctx_fams)
    # Needed multiplier on context families (1 row per family baseline) to hit target_ctx_share
    raw_ctx_mult = (algo_base_sup * target_ctx_share / max(1e-9, (1.0 - target_ctx_share) * ctx_base_sup)) if ctx_base_sup > 0 else 0.0
    bounded_ctx_mult = min(float(max_reuse_cap), max(1.0, raw_ctx_mult))
    w_targeted = {
        fs["family_id"]: (
            min(float(fs["member_count"] * max_reuse_cap), bounded_ctx_mult)
            if fs["track"] == "context_unit"
            else 1.0
        )
        for fs in fam_stats
    }

    # Scenario 4: Bounded family-capped up to 2 rows/algo fam, up to cap*members on ctx fam
    return {
        "family_count": len(fam_stats),
        "algo_family_count": len(algo_fams),
        "context_family_count": len(ctx_fams),
        "raw_ctx_multiplier_for_50_50": round(raw_ctx_mult, 2),
        "bounded_ctx_multiplier_applied": round(bounded_ctx_mult, 2),
        "scenarios": {
            "original_v3_weights": _summarize_weights(
                "original_v3_weights",
                w_orig,
                "1x all algo rows + 2x all context rows (matches scripts/colab_round3_data.py)",
            ),
            "uniform_family_1x": _summarize_weights(
                "uniform_family_1x",
                w_unif,
                "1 representative row per family (eliminates 51-row cluster concentration)",
            ),
            "targeted_bounded_reuse": _summarize_weights(
                "targeted_bounded_reuse",
                w_targeted,
                f"1 row/algo family + bounded context upweighting (max {max_reuse_cap}x reuse) toward {int(target_ctx_share*100)}% context tokens",
            ),
        },
    }


if __name__ == "__main__":
    import sys

    audit = audit_local_v3_coverage()
    if "--tokens" in sys.argv:
        astra_rows = [m for f in audit["astra_all_pass_families"] for m in f["members"]]
        tok = tokenize_v3_rows_local(astra_rows)
        tok_summary = {k: v for k, v in tok.items() if k != "per_row"}
        print(json.dumps(tok_summary, indent=2))
    else:
        summary = {
            k: v
            for k, v in audit.items()
            if k not in ("all_families", "astra_all_pass_families", "refined_candidate_families", "gate_by_id", "repaired_ids")
        }
        print(json.dumps(summary, indent=2))
