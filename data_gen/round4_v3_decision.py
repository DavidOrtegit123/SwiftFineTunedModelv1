"""Fail-closed binder for Round 4 §2 v3 feasibility decision (75/51 -> 74/51).

Strictly $0 offline, read-only on all historical inputs and `configs/round4_split_manifest.json`:
1. Replays the previous control chain in order:
   Checkpoint 9 -> training supply decision (`06c42904...`, 75/51)
   -> `checkpoint9_v3_feasibility/sha256.json` (`1f1785b8...`, all 5 evidence files)
   -> `results/round4_s2_v3_feasibility_decision.json` (`3c4e6cab...`, 74/51).
2. Rederives both joined-view overlaps (`r4_q2_000772` vs `r3_algo_0064` and `r3_algo_0350`,
   each `code_ngram_overlap:11`) live from joined SFT+RL rows via `CorpusDedupIndex`,
   confirming single-view SFT/RL misses them while joined-view catches both.
3. Enforces whole-family exclusion on BOTH sides:
   - Round 4 side: `fam_5b74f0bbf50829de` (`r4_q2_000772` + any siblings) excluded across
     SFT, RL, repairs, and holdout eligibility -> 129 families / 130 SFT & RL pairs / 0 repairs,
     236 excluded, 45 quarantined, 74 algo / 51 context eligible (gaps 26/49), survivor hashes
     `8d89998e...` / `1e365936...`, 4 Round 4 training-only families unchanged.
   - Local v3 side: `fam_38902d93aa99fc2b` (`r3_algo_0064`, `r3_algo_0350` + any siblings)
     excluded across all v3 candidate views.
4. Fails closed on stale SFT/RL fingerprints, changed evidence files, missing siblings,
   unpaired SFT/RL rows, altered decisions, or any unrecorded overlap (including overlaps
   detectable only after joining SFT and RL views).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from data_gen.dedup import CorpusDedupIndex, file_sha256, fingerprint_record
from data_gen.round4_batch5 import fingerprint, read
from data_gen.round4_batch6 import BASE
from data_gen.round4_checkpoint6_review import filter_blocked_records
from data_gen.round4_checkpoint9_control import (
    PRIOR_BATCH23_RETAIN_IDS,
    SURVIVING_51_CTX_FAMILIES_SHA256,
)
from data_gen.round4_context_audit import _id_list_sha256
from data_gen.round4_lineage import _audit_overlaps, _read_jsonl
from data_gen.round4_quality import ROOT, check_pairs, review_families
from data_gen.round4_split import cluster_candidate_families
from data_gen.round4_training_audit import AUDIT_DIR
from data_gen.round4_training_decision import (
    EXPECTED_TRAINING_ONLY_IDS,
    TRAINING_SUPPLY_DECISION_FILE,
    TRAINING_SUPPLY_DECISION_SHA256,
    validate_training_supply_decision,
)
from data_gen.round4_v3_feasibility import (
    MANIFEST_PATH,
    V3_RL_PATH,
    V3_SFT_PATH,
    verify_frozen_manifest_bindings,
)

V3_FEASIBILITY_DIR = BASE / "checkpoint9_v3_feasibility"
V3_FEASIBILITY_MANIFEST_SHA256 = (
    "1f1785b821ae3808cd31b605f75faf5d486c2251e33c52153db3bbc9b2ad72af"
)
EXPECTED_V3_FEASIBILITY_FILES: frozenset[str] = frozenset({
    "step1_decision_binding.json",
    "step2_v3_coverage_audit.json",
    "step3_docker_probes.jsonl",
    "step3_sample_review.jsonl",
    "step4_token_and_weighting_analysis.json",
})

V3_FEASIBILITY_DECISION_FILE = ROOT / "results/round4_s2_v3_feasibility_decision.json"
V3_FEASIBILITY_DECISION_SHA256 = (
    "3c4e6cabbc5ee4766722100b66a04f2e74a8a63e7485e1b0d92225b75d5fd6f1"
)
SURVIVING_74_ALGO_FAMILIES_SHA256 = (
    "8d89998eb4c6e5eb659b81a30f42477abec2e17684010571d1718caf7f186222"
)


def join_paired_sft_rl(
    sft_rows: list[dict[str, Any]],
    rl_rows: list[dict[str, Any]],
    *,
    label: str,
    require_same_prompt: bool = True,
) -> list[dict[str, Any]]:
    """Join SFT and RL rows strictly 1-to-1 by ID, failing closed on missing or duplicate rows."""
    sft_by_id: dict[str, dict[str, Any]] = {}
    for row in sft_rows:
        rid = str(row.get("id") or "").strip()
        if not rid:
            raise ValueError(f"{label} SFT row missing non-empty id")
        if rid in sft_by_id:
            raise ValueError(f"Duplicate {label} SFT id: {rid}")
        sft_by_id[rid] = row

    rl_by_id: dict[str, dict[str, Any]] = {}
    for row in rl_rows:
        rid = str(row.get("id") or "").strip()
        if not rid:
            raise ValueError(f"{label} RL row missing non-empty id")
        if rid in rl_by_id:
            raise ValueError(f"Duplicate {label} RL id: {rid}")
        rl_by_id[rid] = row

    missing_rl = sorted(set(sft_by_id) - set(rl_by_id))
    missing_sft = sorted(set(rl_by_id) - set(sft_by_id))
    if missing_rl or missing_sft:
        raise ValueError(
            f"{label} SFT/RL pair mismatch: missing_rl={missing_rl[:5]}, missing_sft={missing_sft[:5]}"
        )

    joined: list[dict[str, Any]] = []
    for rid in sorted(sft_by_id):
        sr = sft_by_id[rid]
        rr = rl_by_id[rid]
        if require_same_prompt and sr.get("user") != rr.get("user"):
            raise ValueError(f"{label} user prompt mismatch between SFT and RL for {rid}")
        if "family_id" in sr and "family_id" in rr and sr["family_id"] != rr["family_id"]:
            raise ValueError(f"{label} family_id mismatch between SFT and RL for {rid}")
        merged = dict(sr)
        merged["context"] = rr.get("context", sr.get("context", ""))
        merged["tests"] = rr.get("tests", sr.get("tests", ""))
        if "track" not in merged and "track" in rr:
            merged["track"] = rr["track"]
        if "kind" not in merged and "kind" in rr:
            merged["kind"] = rr["kind"]
        if "pass_marker" not in merged and "pass_marker" in rr:
            merged["pass_marker"] = rr["pass_marker"]
        joined.append(merged)
    return joined


def find_cross_corpus_overlaps(
    v3_records: list[dict[str, Any]],
    r4_records: list[dict[str, Any]],
) -> dict[str, list[dict[str, str]]]:
    """Return {v3_id: [{r4_id, r4_family_id, r4_track, reason}, ...]} deterministically."""
    # Sort inputs by id so match ordering is completely permutation-invariant.
    ordered_r4 = sorted(r4_records, key=lambda r: str(r.get("id", "")))
    ordered_v3 = sorted(v3_records, key=lambda r: str(r.get("id", "")))

    r4_idx = CorpusDedupIndex()
    r4_meta: list[dict[str, str]] = []
    for r in ordered_r4:
        r4_idx.add_record(r, label=str(r["id"]))
        r4_meta.append({
            "r4_id": str(r["id"]),
            "r4_family_id": str(r.get("family_id", "")),
            "r4_track": str(r.get("track", "")),
        })

    hits: dict[str, list[dict[str, str]]] = {}
    for r in ordered_v3:
        fp = fingerprint_record(r)
        matches = r4_idx.find_matches(fp)
        if matches:
            hits[str(r["id"])] = sorted(
                [{**r4_meta[idx], "reason": reason} for idx, reason in matches],
                key=lambda x: (x["r4_id"], x["reason"]),
            )
    return hits


def verify_v3_feasibility_evidence(
    *,
    feasibility_dir: Path = V3_FEASIBILITY_DIR,
    expected_training_supply_decision_sha: str = TRAINING_SUPPLY_DECISION_SHA256,
    verify_pinned_manifest_sha: bool = True,
) -> dict[str, Any]:
    """Fail-closed verification of `checkpoint9_v3_feasibility/sha256.json` and all 5 evidence files."""
    manifest_path = feasibility_dir / "sha256.json"
    if not manifest_path.exists():
        raise ValueError(f"Missing v3 feasibility evidence manifest: {manifest_path}")
    manifest_sha = file_sha256(manifest_path)
    if verify_pinned_manifest_sha and manifest_sha != V3_FEASIBILITY_MANIFEST_SHA256:
        raise ValueError(
            f"v3 feasibility manifest digest mismatch: "
            f"{manifest_sha} != {V3_FEASIBILITY_MANIFEST_SHA256}"
        )
    manifest: dict[str, str] = read(manifest_path)
    if not isinstance(manifest, dict) or set(manifest) != EXPECTED_V3_FEASIBILITY_FILES:
        raise ValueError(
            f"v3 feasibility manifest file set mismatch: "
            f"{sorted(manifest) if isinstance(manifest, dict) else type(manifest)} != {sorted(EXPECTED_V3_FEASIBILITY_FILES)}"
        )

    for rel, expected_sha in sorted(manifest.items()):
        fp = feasibility_dir / rel
        if not fp.exists():
            raise ValueError(f"Missing v3 feasibility evidence file: {rel}")
        actual_sha = file_sha256(fp)
        if actual_sha != expected_sha:
            raise ValueError(
                f"v3 feasibility evidence checksum mismatch for {rel}: {actual_sha} != {expected_sha}"
            )

    step1 = read(feasibility_dir / "step1_decision_binding.json")
    step2 = read(feasibility_dir / "step2_v3_coverage_audit.json")
    step3_probes = _read_jsonl(feasibility_dir / "step3_docker_probes.jsonl")
    step3_sample = _read_jsonl(feasibility_dir / "step3_sample_review.jsonl")
    step4 = read(feasibility_dir / "step4_token_and_weighting_analysis.json")

    if step1.get("training_supply_decision_sha256") != expected_training_supply_decision_sha:
        raise ValueError(
            "step1_decision_binding.json training_supply_decision_sha256 mismatch"
        )
    if len(step3_probes) != 33 or len(step3_sample) != 24:
        raise ValueError(
            f"Unexpected step3 evidence row counts: probes={len(step3_probes)}, sample={len(step3_sample)}"
        )
    if step4.get("token_reproduction_332_screening", {}).get("supervised_tokens") != 79159:
        raise ValueError("step4_token_and_weighting_analysis.json baseline supervised tokens mismatch")

    return {
        "manifest_sha256": manifest_sha,
        "verified_files": len(manifest),
        "file_sha256": dict(sorted(manifest.items())),
        "step1": step1,
        "step2": step2,
        "step3_probe_count": len(step3_probes),
        "step3_sample_count": len(step3_sample),
    }


def apply_and_verify_v3_decision(
    *,
    decision: dict[str, Any],
    all_sft_rows: list[dict[str, Any]],
    all_rl_rows: list[dict[str, Any]],
    all_repairs: list[dict[str, Any]],
    all_families: list[dict[str, Any]],
    prior_kept_families: list[dict[str, Any]],
    v3_sft_rows: list[dict[str, Any]],
    v3_rl_rows: list[dict[str, Any]],
    expected_training_supply_decision_sha: str,
    expected_feasibility_manifest_sha: str,
    prior_flags: list[dict[str, Any]] | None = None,
    enforce_pinned_real_counts: bool = True,
) -> dict[str, Any]:
    """Pure fail-closed verifier binding a v3 feasibility decision onto Round 4 and local v3 pools.

    Separated from filesystem loading so unit tests can directly test stale fingerprints,
    missing siblings, reordered inputs, and joined-only overlaps without duplicating the
    entire checkpoint chain.
    """
    if decision.get("training_supply_decision_sha256") != expected_training_supply_decision_sha:
        raise ValueError("Decision training_supply_decision_sha256 mismatch")
    if decision.get("v3_feasibility_manifest_sha256") != expected_feasibility_manifest_sha:
        raise ValueError("Decision v3_feasibility_manifest_sha256 mismatch")
    if decision.get("full_v3_clearance") is not False:
        raise ValueError("Decision must keep full_v3_clearance=false")
    if decision.get("assignment_authorized") is not False:
        raise ValueError("Decision must keep assignment_authorized=false")
    if decision.get("new_spend_usd") != 0:
        raise ValueError("Decision must record new_spend_usd=0")

    changes = decision.get("changes")
    if not isinstance(changes, list) or not changes:
        raise ValueError("Decision 'changes' must be a non-empty list")

    # 1. Strictly pair Round 4 SFT + RL rows (catches missing RL/SFT siblings!)
    r4_joined_rows = join_paired_sft_rl(all_sft_rows, all_rl_rows, label="Round 4")
    r4_sft_by_id = {r["id"]: r for r in all_sft_rows}
    r4_rl_by_id = {r["id"]: r for r in all_rl_rows}

    # Fast-fail fingerprint & structural checks on decision changes before expensive reclustering
    for ch in changes:
        if not isinstance(ch, dict):
            raise ValueError(f"Invalid change entry: {ch!r}")
        rid = ch.get("id")
        if not isinstance(rid, str) or not rid:
            raise ValueError(f"Missing or invalid change id: {rid!r}")
        if rid not in r4_sft_by_id or rid not in r4_rl_by_id:
            raise ValueError(f"Decision change id missing from Round 4 SFT/RL rows: {rid}")
        actual_sft_fp = fingerprint(r4_sft_by_id[rid])
        actual_rl_fp = fingerprint(r4_rl_by_id[rid])
        if ch.get("source_sha256") != actual_sft_fp:
            raise ValueError(
                f"Stale source_sha256 for {rid}: {ch.get('source_sha256')} != {actual_sft_fp}"
            )
        if ch.get("rl_sha256") != actual_rl_fp:
            raise ValueError(
                f"Stale rl_sha256 for {rid}: {ch.get('rl_sha256')} != {actual_rl_fp}"
            )

    # Verify family membership completeness: every family member must exist in both SFT and RL
    # and every SFT row must belong to its reclustered family (no missing sibling!)
    reclustered_r4 = cluster_candidate_families(all_sft_rows, strict_lineage=True)
    reclustered_fid_by_id = {
        m["id"]: fam["family_id"] for fam in reclustered_r4 for m in fam["members"]
    }
    fam_by_id = {f["family_id"]: f for f in all_families}
    member_fid_by_id: dict[str, str] = {}
    for fam in all_families:
        fid = fam["family_id"]
        if not fam.get("members"):
            raise ValueError(f"Empty Round 4 family: {fid}")
        for m in fam["members"]:
            mid = m["id"]
            if mid not in r4_sft_by_id or mid not in r4_rl_by_id:
                raise ValueError(f"Missing Round 4 sibling {mid} from SFT/RL pairs for family {fid}")
            if mid in member_fid_by_id:
                raise ValueError(f"Duplicate Round 4 member {mid} across families")
            if reclustered_fid_by_id.get(mid) != fid:
                raise ValueError(
                    f"Round 4 family membership drift for {mid}: {fid} != {reclustered_fid_by_id.get(mid)}"
                )
            member_fid_by_id[mid] = fid
    if set(member_fid_by_id) != set(r4_sft_by_id):
        missing = sorted(set(r4_sft_by_id) - set(member_fid_by_id))
        raise ValueError(f"Round 4 rows missing from all_families: {missing[:5]}")

    # 2. Strictly pair local v3 SFT + RL rows and cluster joined v3 rows (permutation-invariant)
    v3_joined_rows = join_paired_sft_rl(v3_sft_rows, v3_rl_rows, label="local v3")
    v3_families = cluster_candidate_families(v3_joined_rows)
    v3_fam_by_id = {f["family_id"]: f for f in v3_families}
    v3_member_to_fid = {m["id"]: f["family_id"] for f in v3_families for m in f["members"]}

    # 3. Rederive single-view (SFT, RL) and joined-view overlaps live across ALL Round 4 rows
    live_sft_hits = find_cross_corpus_overlaps(v3_sft_rows, all_sft_rows)
    live_rl_hits = find_cross_corpus_overlaps(v3_rl_rows, all_rl_rows)
    live_joined_hits = find_cross_corpus_overlaps(v3_joined_rows, r4_joined_rows)

    # Index prior kept families & build prior flags representing the pre-decision state
    prior_kept_by_fid = {f["family_id"]: f for f in prior_kept_families}
    prior_eligible_algo_fids = {
        f["family_id"]
        for f in prior_kept_families
        if f["track"] == "algo_unit" and f["eligible_for_holdout"]
    }
    prior_eligible_ctx_fids = {
        f["family_id"]
        for f in prior_kept_families
        if f["track"] == "context_unit" and f["eligible_for_holdout"]
    }

    # 4. Validate each change entry, fingerprints, rederived joined hits, and both family IDs
    seen_change_ids: set[str] = set()
    blocked_r4_fids_from_decision: set[str] = set()
    blocked_v3_fids_from_decision: set[str] = set()
    rederived_changes: list[dict[str, Any]] = []

    for ch in changes:
        if not isinstance(ch, dict):
            raise ValueError(f"Invalid change entry: {ch!r}")
        rid = ch.get("id")
        if not isinstance(rid, str) or not rid or rid in seen_change_ids:
            raise ValueError(f"Missing or duplicate change id: {rid!r}")
        seen_change_ids.add(rid)

        if rid not in r4_sft_by_id or rid not in r4_rl_by_id:
            raise ValueError(f"Decision change id missing from Round 4 SFT/RL rows: {rid}")
        expected_r4_fid = member_fid_by_id[rid]
        if ch.get("family_id") != expected_r4_fid:
            raise ValueError(
                f"Decision family_id mismatch for {rid}: {ch.get('family_id')!r} != {expected_r4_fid!r}"
            )

        # Fingerprint checks on BOTH SFT and RL rows
        actual_sft_fp = fingerprint(r4_sft_by_id[rid])
        actual_rl_fp = fingerprint(r4_rl_by_id[rid])
        if ch.get("source_sha256") != actual_sft_fp:
            raise ValueError(
                f"Stale source_sha256 for {rid}: {ch.get('source_sha256')} != {actual_sft_fp}"
            )
        if ch.get("rl_sha256") != actual_rl_fp:
            raise ValueError(
                f"Stale rl_sha256 for {rid}: {ch.get('rl_sha256')} != {actual_rl_fp}"
            )

        # Prior disposition check
        if expected_r4_fid not in prior_kept_by_fid:
            raise ValueError(f"Change family {expected_r4_fid} ({rid}) was not kept prior to decision")
        prior_fam = prior_kept_by_fid[expected_r4_fid]
        actual_prior = "eligible_for_holdout" if prior_fam["eligible_for_holdout"] else "training_only"
        if ch.get("prior") != actual_prior:
            raise ValueError(f"Decision prior mismatch for {rid}: {ch.get('prior')!r} != {actual_prior!r}")

        if ch.get("decision") != "exclude":
            raise ValueError(f"Decision for {rid} must be 'exclude', got {ch.get('decision')!r}")
        if not isinstance(ch.get("reason"), str) or not ch["reason"].strip():
            raise ValueError(f"Missing reason for {rid}")

        # Verify v3 family and rederive ALL joined matches live
        v3_fid = ch.get("v3_family_id")
        if not isinstance(v3_fid, str) or v3_fid not in v3_fam_by_id:
            raise ValueError(f"Decision v3_family_id not found in clustered local v3 families: {v3_fid!r}")

        declared_matches = ch.get("v3_joined_matches")
        if not isinstance(declared_matches, dict) or not declared_matches:
            raise ValueError(f"Missing or empty v3_joined_matches for {rid}")

        # Every declared v3 ID must belong to v3_fid
        for v3_id in declared_matches:
            if v3_member_to_fid.get(v3_id) != v3_fid:
                raise ValueError(
                    f"Declared v3 match {v3_id} belongs to {v3_member_to_fid.get(v3_id)!r}, not {v3_fid!r}"
                )

        # Rederive live joined hits between any member of v3_fid and any member of expected_r4_fid
        v3_fam_member_ids = sorted(m["id"] for m in v3_fam_by_id[v3_fid]["members"])
        r4_fam_member_ids = sorted(m["id"] for m in fam_by_id[expected_r4_fid]["members"])
        rederived_joined: dict[str, str] = {}
        rederived_sft: dict[str, str] = {}
        rederived_rl: dict[str, str] = {}

        for v3_id in v3_fam_member_ids:
            for hit in live_joined_hits.get(v3_id, []):
                if hit["r4_family_id"] == expected_r4_fid:
                    rederived_joined[v3_id] = hit["reason"]
            for hit in live_sft_hits.get(v3_id, []):
                if hit["r4_family_id"] == expected_r4_fid:
                    rederived_sft[v3_id] = hit["reason"]
            for hit in live_rl_hits.get(v3_id, []):
                if hit["r4_family_id"] == expected_r4_fid:
                    rederived_rl[v3_id] = hit["reason"]

        if rederived_joined != declared_matches:
            raise ValueError(
                f"Rederived joined matches for {rid} ({expected_r4_fid} <-> {v3_fid}) "
                f"mismatch decision: live={rederived_joined} != declared={declared_matches}"
            )

        blocked_r4_fids_from_decision.add(expected_r4_fid)
        blocked_v3_fids_from_decision.add(v3_fid)
        rederived_changes.append({
            "r4_id": rid,
            "r4_family_id": expected_r4_fid,
            "r4_family_members": r4_fam_member_ids,
            "v3_family_id": v3_fid,
            "v3_family_members": v3_fam_member_ids,
            "sft_view_matches": rederived_sft,
            "rl_view_matches": rederived_rl,
            "joined_view_matches": rederived_joined,
            "joined_only_detection": (not rederived_sft and not rederived_rl and bool(rederived_joined)),
        })

    # 5. Apply whole-family exclusions on Round 4 side and check zero unrecorded overlaps
    new_flags = [
        {"id": ch["id"], "family_id": ch["family_id"], "decision": ch["decision"]}
        for ch in changes
    ]
    reviewed_summary: dict[str, Any] | None = None
    if prior_flags is not None:
        kept_after_v3, reviewed_summary = review_families(
            all_families, list(prior_flags) + new_flags
        )
        # Cross-check exact equivalence with filtering prior_kept_families
        expected_kept_fids = {
            f["family_id"]
            for f in prior_kept_families
            if f["family_id"] not in blocked_r4_fids_from_decision
        }
        if {f["family_id"] for f in kept_after_v3} != expected_kept_fids:
            raise ValueError("review_families kept set differs from prior_kept minus decision exclusions")
        if reviewed_summary != decision.get("conservative"):
            raise ValueError(
                f"Post-v3-decision conservative summary mismatch: "
                f"{reviewed_summary} != {decision.get('conservative')}"
            )
    else:
        kept_after_v3 = [
            f for f in prior_kept_families if f["family_id"] not in blocked_r4_fids_from_decision
        ]
    kept_after_v3_fids = {f["family_id"] for f in kept_after_v3}
    blocked_r4_all_fids = {f["family_id"] for f in all_families} - kept_after_v3_fids

    # Fail closed if ANY live v3 <-> Round 4 hit (SFT, RL, OR joined) touches a surviving Round 4 family!
    unblocked_overlaps: list[dict[str, str]] = []
    for view_name, hits_map in (
        ("sft", live_sft_hits),
        ("rl", live_rl_hits),
        ("joined", live_joined_hits),
    ):
        for v3_id, match_list in sorted(hits_map.items()):
            for m in match_list:
                if m["r4_family_id"] in kept_after_v3_fids:
                    unblocked_overlaps.append({
                        "view": view_name,
                        "v3_id": v3_id,
                        "v3_family_id": v3_member_to_fid.get(v3_id, ""),
                        "r4_id": m["r4_id"],
                        "r4_family_id": m["r4_family_id"],
                        "reason": m["reason"],
                    })
    if unblocked_overlaps:
        raise ValueError(
            f"Unblocked v3 <-> Round 4 overlap(s) remain after applying decision: {unblocked_overlaps}"
        )

    # 6. Verify Round 4 filtered SFT, RL, repairs and whole-family isolation
    filtered_r4 = filter_blocked_records(
        all_sft_rows, all_rl_rows, all_repairs, blocked_r4_all_fids
    )
    check_pairs(**filtered_r4)
    filtered_counts = {k: len(v) for k, v in filtered_r4.items()}
    if filtered_counts != decision.get("filtered_counts"):
        raise ValueError(
            f"Filtered pair counts mismatch: {filtered_counts} != {decision.get('filtered_counts')}"
        )

    # Confirm complete absence of every excluded Round 4 family AND all of its siblings
    blocked_r4_member_ids = {
        m["id"]
        for fid in blocked_r4_fids_from_decision
        for m in fam_by_id[fid]["members"]
    }
    for split_name in ("sft", "rl", "repairs"):
        leaked_fids = [
            r["id"] for r in filtered_r4[split_name] if r.get("family_id") in blocked_r4_all_fids
        ]
        leaked_ids = [
            r["id"] for r in filtered_r4[split_name] if r.get("id") in blocked_r4_member_ids
        ]
        if leaked_fids or leaked_ids:
            raise ValueError(
                f"Blocked Round 4 family/member leaked into {split_name}: fids={leaked_fids}, ids={leaked_ids}"
            )

    # 7. Enforce whole-family exclusion on local v3 side (ALL members of blocked v3 families)
    blocked_v3_member_ids = {
        m["id"]
        for v3_fid in blocked_v3_fids_from_decision
        for m in v3_fam_by_id[v3_fid]["members"]
    }
    surviving_v3_families = [
        f for f in v3_families if f["family_id"] not in blocked_v3_fids_from_decision
    ]
    surviving_v3_sft = [r for r in v3_sft_rows if r["id"] not in blocked_v3_member_ids]
    surviving_v3_rl = [r for r in v3_rl_rows if r["id"] not in blocked_v3_member_ids]
    # Verify zero leakage on v3 side
    for fam in surviving_v3_families:
        if fam["family_id"] in blocked_v3_fids_from_decision:
            raise ValueError(f"Blocked v3 family leaked into surviving_v3_families: {fam['family_id']}")
        for m in fam["members"]:
            if m["id"] in blocked_v3_member_ids:
                raise ValueError(f"Blocked v3 member leaked into surviving_v3_families: {m['id']}")
    if any(r["id"] in blocked_v3_member_ids for r in surviving_v3_sft) or any(
        r["id"] in blocked_v3_member_ids for r in surviving_v3_rl
    ):
        raise ValueError("Blocked v3 member leaked into surviving v3 SFT/RL views")

    # 8. Check exact surviving Round 4 membership, survivor hashes, and training-only preservation
    surv_algo_fids = sorted(
        f["family_id"] for f in kept_after_v3 if f["track"] == "algo_unit" and f["eligible_for_holdout"]
    )
    surv_ctx_fids = sorted(
        f["family_id"] for f in kept_after_v3 if f["track"] == "context_unit" and f["eligible_for_holdout"]
    )
    surv_algo_sha = _id_list_sha256(surv_algo_fids)
    surv_ctx_sha = _id_list_sha256(surv_ctx_fids)

    if surv_algo_sha != decision.get("surviving_algo_families_sha256"):
        raise ValueError(
            f"Surviving algo family hash mismatch: {surv_algo_sha} != {decision.get('surviving_algo_families_sha256')}"
        )
    if surv_ctx_sha != decision.get("surviving_context_families_sha256"):
        raise ValueError(
            f"Surviving context family hash mismatch: {surv_ctx_sha} != {decision.get('surviving_context_families_sha256')}"
        )

    # Confirm exact set-difference membership against prior eligible pools
    expected_algo_fids = sorted(prior_eligible_algo_fids - blocked_r4_fids_from_decision)
    expected_ctx_fids = sorted(prior_eligible_ctx_fids - blocked_r4_fids_from_decision)
    if surv_algo_fids != expected_algo_fids or surv_ctx_fids != expected_ctx_fids:
        raise ValueError("Surviving eligible family membership does not match exact set difference")

    train_only_fams = [f for f in kept_after_v3 if not f["eligible_for_holdout"]]
    train_only_ids = sorted(m["id"] for f in train_only_fams for m in f["members"])
    if train_only_ids != decision.get("training_only_ids"):
        raise ValueError(
            f"Training-only IDs mismatch: {train_only_ids} != {decision.get('training_only_ids')}"
        )

    if enforce_pinned_real_counts:
        if surv_algo_sha != SURVIVING_74_ALGO_FAMILIES_SHA256:
            raise ValueError(
                f"Surviving 74-algo hash mismatch: {surv_algo_sha} != {SURVIVING_74_ALGO_FAMILIES_SHA256}"
            )
        if surv_ctx_sha != SURVIVING_51_CTX_FAMILIES_SHA256:
            raise ValueError(
                f"Surviving 51-context hash mismatch: {surv_ctx_sha} != {SURVIVING_51_CTX_FAMILIES_SHA256}"
            )
        if tuple(train_only_ids) != EXPECTED_TRAINING_ONLY_IDS:
            raise ValueError(f"Expected unchanged 4 training-only IDs, got {train_only_ids}")
        if not PRIOR_BATCH23_RETAIN_IDS.issubset(set(train_only_ids)):
            raise ValueError("Prior Batch 2/3 retains missing after v3 decision")

    return {
        "rederived_changes": rederived_changes,
        "blocked_r4_family_ids": sorted(blocked_r4_fids_from_decision),
        "blocked_r4_member_ids": sorted(blocked_r4_member_ids),
        "blocked_v3_family_ids": sorted(blocked_v3_fids_from_decision),
        "blocked_v3_member_ids": sorted(blocked_v3_member_ids),
        "filtered_counts": filtered_counts,
        "filtered_r4": filtered_r4,
        "kept_after_v3": kept_after_v3,
        "reviewed_summary": reviewed_summary,
        "surviving_algo_family_ids": surv_algo_fids,
        "surviving_context_family_ids": surv_ctx_fids,
        "surviving_algo_families_sha256": surv_algo_sha,
        "surviving_context_families_sha256": surv_ctx_sha,
        "training_only_ids": train_only_ids,
        "surviving_v3_family_count": len(surviving_v3_families),
        "surviving_v3_row_count": len(surviving_v3_sft),
        "surviving_v3_families": surviving_v3_families,
        "live_overlap_counts": {
            "sft_view_hits": len(live_sft_hits),
            "rl_view_hits": len(live_rl_hits),
            "joined_view_hits": len(live_joined_hits),
        },
        "zero_r4_leakage": True,
        "zero_v3_leakage": True,
    }


def validate_v3_feasibility_decision(
    *,
    base: Path = BASE,
    audit_dir: Path = AUDIT_DIR,
    training_supply_decision_path: Path = TRAINING_SUPPLY_DECISION_FILE,
    feasibility_dir: Path = V3_FEASIBILITY_DIR,
    decision_path: Path = V3_FEASIBILITY_DECISION_FILE,
    v3_sft_path: Path = V3_SFT_PATH,
    v3_rl_path: Path = V3_RL_PATH,
    verify_pinned_feasibility_sha: bool = True,
    verify_pinned_decision_sha: bool = True,
    verify_frozen_manifest: bool = True,
    check_overlaps: bool = False,
    prev_bound: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fail-closed end-to-end binding: Checkpoint 9 -> training supply -> v3 evidence -> v3 decision (74/51)."""
    # 1. Replay previous inventory (75/51)
    if prev_bound is None:
        prev_bound = validate_training_supply_decision(
            base=base,
            audit_dir=audit_dir,
            decision_path=training_supply_decision_path,
            check_overlaps=check_overlaps,
        )

    # 2. Pin 5-file v3 feasibility evidence manifest (`1f1785b8...`)
    evidence_info = verify_v3_feasibility_evidence(
        feasibility_dir=feasibility_dir,
        expected_training_supply_decision_sha=prev_bound["training_supply_decision_sha256"],
        verify_pinned_manifest_sha=verify_pinned_feasibility_sha,
    )

    # 3. Pin Astra v3 feasibility decision (`3c4e6cab...`)
    if not decision_path.exists():
        raise ValueError(f"Missing v3 feasibility decision file: {decision_path}")
    decision_sha = file_sha256(decision_path)
    if verify_pinned_decision_sha and decision_sha != V3_FEASIBILITY_DECISION_SHA256:
        raise ValueError(
            f"v3 feasibility decision digest mismatch: {decision_sha} != {V3_FEASIBILITY_DECISION_SHA256}"
        )
    decision: dict[str, Any] = read(decision_path)

    # 4. Verify frozen split manifest bindings (5 files) read-only
    manifest_info = verify_frozen_manifest_bindings(MANIFEST_PATH) if verify_frozen_manifest else None
    if manifest_info is not None:
        if evidence_info["step2"].get("manifest_hash") != manifest_info["manifest_hash"]:
            raise ValueError("step2_v3_coverage_audit.json manifest_hash differs from frozen manifest")

    # 5. Load local v3 SFT/RL files and all 438 Round 4 pairs
    v3_sft_rows = _read_jsonl(v3_sft_path)
    v3_rl_rows = _read_jsonl(v3_rl_path)
    all_sft_rows = prev_bound["all_sft_rows"]
    all_rl_rows = prev_bound["all_rl_rows"]
    all_families = prev_bound["all_families"]
    prior_kept_families = prev_bound["kept_after_review"]

    # Retrieve all 31 raw repairs by checking Checkpoint 9 overlay through review_families
    # Reconstruct exact prior conservative flags by comparing all_families against prior_kept_families
    # and checking exact conservative counts via review_families!
    prior_kept_fids = {f["family_id"] for f in prior_kept_families}
    prior_summary = prev_bound["after_review_conservative"]
    if (
        prior_summary["families"] != 130
        or prior_summary["rows"] != 131
        or prior_summary["excluded_families"] != 235
        or prior_summary["quarantined_families"] != 45
        or prior_summary["eligible"] != {"algo_unit": 75, "context_unit": 51}
    ):
        raise ValueError(f"Unexpected previous inventory before v3 decision: {prior_summary}")

    all_repairs = prev_bound.get("all_repairs", prev_bound["filtered_after_review"]["repairs"])
    prior_flags = prev_bound.get("flags_after_review")

    applied = apply_and_verify_v3_decision(
        decision=decision,
        all_sft_rows=all_sft_rows,
        all_rl_rows=all_rl_rows,
        all_repairs=all_repairs,
        all_families=all_families,
        prior_kept_families=prior_kept_families,
        v3_sft_rows=v3_sft_rows,
        v3_rl_rows=v3_rl_rows,
        expected_training_supply_decision_sha=prev_bound["training_supply_decision_sha256"],
        expected_feasibility_manifest_sha=evidence_info["manifest_sha256"],
        prior_flags=prior_flags,
        enforce_pinned_real_counts=True,
    )

    kept_after = applied["kept_after_v3"]
    if applied["reviewed_summary"] is not None:
        post_summary = applied["reviewed_summary"]
    else:
        n_new_excl = len(applied["blocked_r4_family_ids"])
        algo_elig = len(applied["surviving_algo_family_ids"])
        ctx_elig = len(applied["surviving_context_family_ids"])
        post_summary = {
            "families": len(kept_after),
            "rows": sum(len(f["members"]) for f in kept_after),
            "excluded_families": prior_summary["excluded_families"] + n_new_excl,
            "quarantined_families": prior_summary["quarantined_families"],
            "eligible": {"algo_unit": algo_elig, "context_unit": ctx_elig},
            "deficits": {"algo_unit": max(0, 100 - algo_elig), "context_unit": max(0, 100 - ctx_elig)},
            "track_minimum_met": (algo_elig >= 100 and ctx_elig >= 100),
        }

    if post_summary != decision.get("conservative"):
        raise ValueError(
            f"Post-v3-decision conservative summary mismatch: {post_summary} != {decision.get('conservative')}"
        )
    if (
        post_summary["families"] != 129
        or post_summary["rows"] != 130
        or post_summary["excluded_families"] != 236
        or post_summary["quarantined_families"] != 45
        or post_summary["eligible"] != {"algo_unit": 74, "context_unit": 51}
        or post_summary["deficits"] != {"algo_unit": 26, "context_unit": 49}
        or post_summary["track_minimum_met"] is not False
    ):
        raise ValueError(f"Unexpected post-v3-decision conservative inventory: {post_summary}")

    if check_overlaps:
        _audit_overlaps(all_sft_rows)

    return {
        "checkpoint9_manifest_sha256": prev_bound["checkpoint9_manifest_sha256"],
        "batch9_decision_sha256": prev_bound["batch9_decision_sha256"],
        "training_audit_manifest_sha256": prev_bound["training_audit_manifest_sha256"],
        "training_supply_decision_sha256": prev_bound["training_supply_decision_sha256"],
        "v3_feasibility_manifest_sha256": evidence_info["manifest_sha256"],
        "v3_feasibility_verified_files": evidence_info["verified_files"],
        "v3_feasibility_decision_sha256": decision_sha,
        "manifest_hash": manifest_info["manifest_hash"] if manifest_info else None,
        "previous_conservative": prior_summary,
        "after_v3_decision_conservative": post_summary,
        "filtered_counts": applied["filtered_counts"],
        "training_only_ids": applied["training_only_ids"],
        "surviving_74_algo_families_sha256": applied["surviving_algo_families_sha256"],
        "surviving_51_context_families_sha256": applied["surviving_context_families_sha256"],
        "rederived_changes": applied["rederived_changes"],
        "blocked_r4_family_ids": applied["blocked_r4_family_ids"],
        "blocked_r4_member_ids": applied["blocked_r4_member_ids"],
        "blocked_v3_family_ids": applied["blocked_v3_family_ids"],
        "blocked_v3_member_ids": applied["blocked_v3_member_ids"],
        "surviving_v3_family_count": applied["surviving_v3_family_count"],
        "surviving_v3_row_count": applied["surviving_v3_row_count"],
        "live_overlap_counts": applied["live_overlap_counts"],
        "zero_r4_leakage": applied["zero_r4_leakage"],
        "zero_v3_leakage": applied["zero_v3_leakage"],
        "full_v3_clearance": False,
        "assignment_authorized": False,
        "new_spend_usd": 0,
        "all_sft_rows": all_sft_rows,
        "all_rl_rows": all_rl_rows,
        "all_families": all_families,
        "kept_after_v3": kept_after,
        "filtered_r4": applied["filtered_r4"],
        "surviving_v3_families": applied["surviving_v3_families"],
    }


if __name__ == "__main__":
    bound = validate_v3_feasibility_decision(check_overlaps=False)
    summary = {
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
    print(json.dumps(summary, indent=2))
