"""Fail-closed Checkpoint 9 control verifier, Astra Batch 9 decision overlay, and 4-row Docker replay.

Strictly $0 offline:
- Verifies all 12 files in `data/synth/round4/checkpoint9_snapshot/` (`89637b0d...`) against
  both snapshot and `data/synth/round4/batch9/` working copies.
- Verifies ordered, complete, non-overlapping coverage of the 3 group journals (`001621`,
  `001625`, `001629`) over the attempted prefix `001621..001632` (<= 4 roots per group) and
  confirms no unresolved in-flight marker exists.
- Binds all prior layers via `validate_batch8_control_overlay()` (Checkpoint 8, Stage 1,
  Checkpoint 6, frozen rules, Batch 5/6/Stage 1/Batch 8 stops), replays `inspect()` on Batch 9
  to reproduce exact 75/52 before Astra's override, and verifies ledger `$2.106333146`, 16 calls,
  4 reviews, and all source fingerprints.
- Applies `results/round4_s2_batch9_decision.json` (`b9bc5e87...`) separately: quarantines
  `r4_q2_001624` (`fam_627a3254e7f9f466`), reproduces exact 75/51 conservative inventory
  (214 families, 238 SFT/RL pairs, 31 repairs, 161 excluded, 35 quarantined, gaps 25/49),
  verifies surviving eligible family digests (`7f4925c5...` / `1e365936...`), and matches the
  exact 85 pending training-only families (`d3bf05bd...`), 108 pending members (`2cca72a6...`),
  and 31 repair links while preserving the 3 earlier Batch 2/3 retains (`000701`/`000709`/`000751`).
- Replays all 4 Batch 9 suites and saved probes twice in isolated Docker Swift 5 `-Onone`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from data_gen.dedup import file_sha256
from data_gen.round3_deepseek_synth import FLAGS_SWIFT5
from data_gen.round4_batch5 import IMAGE, fingerprint, read
from data_gen.round4_batch6 import BASE
from data_gen.round4_batch9 import (
    BUDGET_FILE as B9_BUDGET_FILE,
    MARKER_FILE as B9_MARKER_FILE,
    REPORT_FILE as B9_REPORT_FILE,
    REVIEW_FILE as B9_REVIEW_FILE,
    RL_FILE as B9_RL_FILE,
    SFT_FILE as B9_SFT_FILE,
    STATE_FILE as B9_STATE_FILE,
    STOP_FILE as B9_STOP_FILE,
    inspect as inspect_batch9,
)
from data_gen.round4_batch9_control import (
    SURVIVING_75_ALGO_FAMILIES_SHA256,
    validate_batch8_control_overlay,
)
from data_gen.round4_checkpoint6_review import filter_blocked_records
from data_gen.round4_context_audit import _id_list_sha256
from data_gen.round4_lineage import _audit_overlaps, _read_jsonl
from data_gen.round4_quality import ROOT, check_pairs, review_families
from data_gen.round4_split import cluster_candidate_families
from eval.benchmarks import extract_code
from eval.sandbox import CompilePool, cleanup_job, run_binary
from scripts.colab_phase1_data import UNIT_PASS_MARKER, assemble_unit_test_swift

SNAP9_DIR = BASE / "checkpoint9_snapshot"
SNAP9_MANIFEST_SHA256 = "89637b0dcd4164147360f503d2179f4a1f1b6d8d13b64dbeeee53d1e061c938e"
BATCH9_DECISION_FILE = ROOT / "results/round4_s2_batch9_decision.json"
BATCH9_DECISION_SHA256 = "b9bc5e872d50f0ce2774396b84c2098eb7f35dacf1378aa96c4efba9b550a940"
BATCH9_FINAL_USD = 2.106333146
SURVIVING_51_CTX_FAMILIES_SHA256 = "1e36593677f2d0fc1a7be32f3f80e0d49a41c7b13050f00dd930cbfeb57b3d2a"
PENDING_85_FAMILIES_SHA256 = "d3bf05bd20dc36e75f0b80a11dd7c34f4a8c161bfe8eff608178c8448c41354c"
PENDING_108_MEMBERS_SHA256 = "2cca72a67ed3a21a81afb7b1eee3faed9c43715ac6ce29be5e5643a5c7f2c374"

PRIOR_BATCH23_RETAIN_IDS: frozenset[str] = frozenset({
    "r4_q2_000701",
    "r4_q2_000709",
    "r4_q2_000751",
})

BATCH9_ALL_4_IDS: tuple[str, ...] = (
    "r4_q2_001624",
    "r4_q2_001625",
    "r4_q2_001626",
    "r4_q2_001631",
)

EXPECTED_GROUP_JOURNALS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "r4_batch9_group_r4_q2_001621.json",
        ("r4_q2_001621", "r4_q2_001622", "r4_q2_001623", "r4_q2_001624"),
    ),
    (
        "r4_batch9_group_r4_q2_001625.json",
        ("r4_q2_001625", "r4_q2_001626", "r4_q2_001627", "r4_q2_001628"),
    ),
    (
        "r4_batch9_group_r4_q2_001629.json",
        ("r4_q2_001629", "r4_q2_001630", "r4_q2_001631", "r4_q2_001632"),
    ),
)


def verify_checkpoint9_snapshot(
    base: Path = BASE,
    stage_dir: Path | None = None,
) -> dict[str, Any]:
    """Verify all 12 files in `checkpoint9_snapshot/` against manifest, `batch9/` working copies, and group journals."""
    snap9 = base / "checkpoint9_snapshot"
    work9 = stage_dir if stage_dir is not None else (base / "batch9")
    manifest_path = snap9 / "sha256.json"
    if not manifest_path.exists():
        raise ValueError(f"Missing Checkpoint 9 manifest: {manifest_path}")
    actual_manifest_sha = file_sha256(manifest_path)
    if actual_manifest_sha != SNAP9_MANIFEST_SHA256:
        raise ValueError(
            f"checkpoint9_snapshot/sha256.json digest mismatch: "
            f"{actual_manifest_sha} != {SNAP9_MANIFEST_SHA256}"
        )
    manifest: dict[str, str] = read(manifest_path)
    if len(manifest) != 12:
        raise ValueError(f"Expected 12 files in Checkpoint 9 manifest, got {len(manifest)}")

    if (work9 / B9_MARKER_FILE).exists():
        raise ValueError(f"Unresolved Batch 9 in-flight marker present: {work9 / B9_MARKER_FILE}")

    for rel, expected_sha in sorted(manifest.items()):
        snap_file = snap9 / rel
        work_file = work9 / rel
        if not snap_file.exists():
            raise ValueError(f"Missing Checkpoint 9 snapshot file: {rel}")
        if not work_file.exists():
            raise ValueError(f"Missing Batch 9 working copy: {rel}")
        if file_sha256(snap_file) != expected_sha:
            raise ValueError(f"Checkpoint 9 snapshot digest mismatch for {rel}")
        if file_sha256(work_file) != expected_sha:
            raise ValueError(f"Batch 9 working copy differs from snapshot for {rel}")

    # Verify ordered, complete, non-overlapping group journals (<= 4 per group) covering 001621..001632
    journal_files = sorted(p.name for p in work9.glob("r4_batch9_group_*.json"))
    expected_journal_names = [name for name, _ in EXPECTED_GROUP_JOURNALS]
    if journal_files != expected_journal_names:
        raise ValueError(
            f"Batch 9 group journals mismatch: found {journal_files}, expected {expected_journal_names}"
        )
    covered_ids: list[str] = []
    seen_ids: set[str] = set()
    for jname, expected_ids in EXPECTED_GROUP_JOURNALS:
        if jname not in manifest:
            raise ValueError(f"Group journal {jname} missing from Checkpoint 9 manifest")
        group_ids = read(work9 / jname)
        if not isinstance(group_ids, list) or not 1 <= len(group_ids) <= 4:
            raise ValueError(f"Invalid group journal size/type in {jname}: {group_ids!r}")
        if tuple(group_ids) != expected_ids:
            raise ValueError(f"Group journal {jname} contents mismatch: {group_ids!r} != {expected_ids!r}")
        for sid in group_ids:
            if sid in seen_ids:
                raise ValueError(f"Overlapping seed_id {sid} across Batch 9 group journals")
            seen_ids.add(sid)
            covered_ids.append(sid)

    attempts = _read_jsonl(work9 / B9_STATE_FILE)
    attempted_set = {r["seed_id"] for r in attempts}
    if len(attempts) != len(covered_ids) or attempted_set != seen_ids:
        raise ValueError(
            f"Batch 9 group journal coverage ({len(covered_ids)}) does not match attempts ({len(attempts)})"
        )

    b9_stop = read(work9 / B9_STOP_FILE)
    if (
        b9_stop.get("stop_reason") != "duplicate_limit"
        or b9_stop.get("attempted") != 12
        or b9_stop.get("remaining") != 48
        or round(float(b9_stop.get("cumulative_usd", 0.0)), 9) != BATCH9_FINAL_USD
    ):
        raise ValueError(f"Batch 9 terminal stop altered: {b9_stop}")

    return {
        "manifest_sha256": actual_manifest_sha,
        "verified_files": len(manifest),
        "verified_group_journals": len(EXPECTED_GROUP_JOURNALS),
        "covered_seed_ids": covered_ids,
        "batch9_stop": b9_stop["stop_reason"],
        "batch9_attempted": b9_stop["attempted"],
        "batch9_remaining": b9_stop["remaining"],
        "batch9_cumulative_usd": b9_stop["cumulative_usd"],
    }


def _validate_decision_payload(
    decision: dict[str, Any],
    *,
    work9: Path,
    b9_sft_by_id: dict[str, dict[str, Any]],
    b9_rev_by_id: dict[str, dict[str, Any]],
    by_member_fid: dict[str, str],
) -> list[dict[str, Any]]:
    """Fail-closed validation of Astra's Batch 9 decision overlay JSON."""
    if decision.get("checkpoint9_manifest_sha256") != SNAP9_MANIFEST_SHA256:
        raise ValueError(
            f"Decision checkpoint9_manifest_sha256 mismatch: {decision.get('checkpoint9_manifest_sha256')!r}"
        )
    actual_rev_sha = file_sha256(work9 / B9_REVIEW_FILE)
    if decision.get("batch9_review_sha256") != actual_rev_sha:
        raise ValueError(
            f"Decision batch9_review_sha256 mismatch: {decision.get('batch9_review_sha256')!r} != {actual_rev_sha}"
        )
    actual_sft_sha = file_sha256(work9 / B9_SFT_FILE)
    if decision.get("batch9_sft_sha256") != actual_sft_sha:
        raise ValueError(
            f"Decision batch9_sft_sha256 mismatch: {decision.get('batch9_sft_sha256')!r} != {actual_sft_sha}"
        )

    changes = decision.get("changes")
    if not isinstance(changes, list) or not changes:
        raise ValueError("Decision overlay must contain a non-empty 'changes' list")

    seen_ids: set[str] = set()
    fid_decisions: dict[str, str] = {}
    override_flags: list[dict[str, Any]] = []

    for ch in changes:
        if not isinstance(ch, dict):
            raise ValueError(f"Invalid change entry in decision overlay: {ch!r}")
        rid = ch.get("id")
        if not isinstance(rid, str) or not rid:
            raise ValueError(f"Missing id in decision change: {ch!r}")
        if rid in seen_ids:
            raise ValueError(f"Duplicate id in decision overlay: {rid}")
        seen_ids.add(rid)

        if rid not in b9_sft_by_id or rid not in b9_rev_by_id:
            raise ValueError(f"Decision change references unknown Batch 9 id: {rid}")
        row = b9_sft_by_id[rid]
        rev = b9_rev_by_id[rid]

        expected_fid = by_member_fid.get(rid)
        if ch.get("family_id") != row.get("family_id") or ch.get("family_id") != expected_fid:
            raise ValueError(
                f"Decision family_id mismatch for {rid}: "
                f"{ch.get('family_id')!r} != row={row.get('family_id')!r} / reclustered={expected_fid!r}"
            )
        actual_fp = fingerprint(row)
        if ch.get("source_sha256") != actual_fp or rev.get("source_sha256") != actual_fp:
            raise ValueError(f"Stale source_sha256 in decision overlay for {rid}")
        if ch.get("prior") != rev.get("decision"):
            raise ValueError(
                f"Decision prior mismatch for {rid}: {ch.get('prior')!r} != {rev.get('decision')!r}"
            )
        new_dec = ch.get("decision")
        if new_dec not in ("exclude", "quarantine", "accept"):
            raise ValueError(f"Invalid decision value for {rid}: {new_dec!r}")
        if new_dec == ch.get("prior"):
            raise ValueError(f"No-op decision override for {rid}: {new_dec!r}")
        reason = ch.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"Missing reason in decision overlay for {rid}")

        prev_fid_dec = fid_decisions.get(expected_fid)
        if prev_fid_dec is not None and prev_fid_dec != new_dec:
            raise ValueError(
                f"Conflicting decisions for family {expected_fid}: {prev_fid_dec!r} vs {new_dec!r}"
            )
        fid_decisions[expected_fid] = new_dec

        if new_dec in ("exclude", "quarantine"):
            override_flags.append({
                "id": rid,
                "family_id": expected_fid,
                "decision": new_dec,
            })

    return override_flags


def validate_checkpoint9_decision_overlay(
    *,
    base: Path = BASE,
    stage_dir: Path | None = None,
    decision_path: Path = BATCH9_DECISION_FILE,
    verify_pinned_decision_sha: bool = True,
    check_overlaps: bool = False,
) -> dict[str, Any]:
    """Fail-closed validation of Checkpoint 9 snapshot, prior controls, 75/52 pre-override,
    and 75/51 post-override with exact survivor and pending training-only digests."""
    work9 = stage_dir if stage_dir is not None else (base / "batch9")
    snap9_info = verify_checkpoint9_snapshot(base=base, stage_dir=work9)
    ov8 = validate_batch8_control_overlay(base=base)

    replayed_report, awaiting, next_group, combined_438_sft = inspect_batch9(
        base=base, stage_dir=work9, check_overlaps=check_overlaps, overlay=ov8
    )
    saved_report = read(work9 / B9_REPORT_FILE)
    if replayed_report != saved_report:
        raise ValueError("Replayed Batch 9 report differs from saved r4_batch9_report.json")
    if (
        replayed_report["attempted"] != 12
        or replayed_report["remaining"] != 48
        or replayed_report["next_dispatch"] != 0
        or replayed_report["stop_reason"] != "duplicate_limit"
        or replayed_report["tripped_stop"] != "duplicate_limit"
        or awaiting
        or next_group
    ):
        raise ValueError("Batch 9 terminal state / 48-root untouched invariant failed")
    if round(replayed_report["cumulative_usd"], 9) != BATCH9_FINAL_USD:
        raise ValueError(f"Unexpected Batch 9 cumulative USD: {replayed_report['cumulative_usd']}")

    b9_sft = _read_jsonl(work9 / B9_SFT_FILE)
    b9_rl = _read_jsonl(work9 / B9_RL_FILE)
    b9_reviews = _read_jsonl(work9 / B9_REVIEW_FILE)
    if len(b9_sft) != 4 or len(b9_rl) != 4 or len(b9_reviews) != 4:
        raise ValueError(
            f"Expected 4/4/4 Batch 9 SFT/RL/review rows, got {len(b9_sft)}/{len(b9_rl)}/{len(b9_reviews)}"
        )

    b9_sft_by_id = {r["id"]: r for r in b9_sft}
    b9_rev_by_id = {r["id"]: r for r in b9_reviews}
    if tuple(sorted(b9_sft_by_id)) != BATCH9_ALL_4_IDS or tuple(sorted(b9_rev_by_id)) != BATCH9_ALL_4_IDS:
        raise ValueError(f"Unexpected Batch 9 SFT/review IDs: {sorted(b9_sft_by_id)}")

    combined_sft = list(ov8["pairs"]["sft"]) + list(b9_sft)
    combined_rl = list(ov8["pairs"]["rl"]) + list(b9_rl)
    combined_repairs = list(ov8["pairs"]["repairs"])
    if len(combined_sft) != 438 or len(combined_rl) != 438 or len(combined_repairs) != 31:
        raise ValueError(
            f"Unexpected combined pair counts: {len(combined_sft)}/{len(combined_rl)}/{len(combined_repairs)}"
        )
    check_pairs(sft=combined_sft, rl=combined_rl, repairs=combined_repairs)
    if check_overlaps:
        _audit_overlaps(combined_sft)

    # Full-corpus reclustering BEFORE blocking
    all_families = cluster_candidate_families(combined_sft, strict_lineage=True)
    by_member_fid = {m["id"]: fam["family_id"] for fam in all_families for m in fam["members"]}

    # Pre-override (historical Checkpoint 9: 75/52)
    b9_hist_blocked = [
        {"id": r["id"], "family_id": by_member_fid[r["id"]], "decision": r["decision"]}
        for r in b9_reviews
        if r["decision"] != "accept"
    ]
    pre_override_flags = list(ov8["all_conservative_flags"]) + b9_hist_blocked
    kept_pre, summary_pre = review_families(all_families, pre_override_flags)
    if summary_pre != replayed_report["reviewed_inventory"]:
        raise ValueError(
            f"Pre-override reclustered summary mismatch: {summary_pre} != {replayed_report['reviewed_inventory']}"
        )
    if (
        summary_pre["families"] != 215
        or summary_pre["rows"] != 239
        or summary_pre["excluded_families"] != 161
        or summary_pre["quarantined_families"] != 34
        or summary_pre["eligible"] != {"algo_unit": 75, "context_unit": 52}
    ):
        raise ValueError(f"Unexpected pre-override Checkpoint 9 summary: {summary_pre}")

    # Load and validate Astra's Batch 9 decision overlay separately
    if not decision_path.exists():
        raise ValueError(f"Missing Batch 9 decision overlay: {decision_path}")
    decision_sha = file_sha256(decision_path)
    if verify_pinned_decision_sha and decision_sha != BATCH9_DECISION_SHA256:
        raise ValueError(
            f"Batch 9 decision overlay digest mismatch: {decision_sha} != {BATCH9_DECISION_SHA256}"
        )
    decision = read(decision_path)
    override_flags = _validate_decision_payload(
        decision,
        work9=work9,
        b9_sft_by_id=b9_sft_by_id,
        b9_rev_by_id=b9_rev_by_id,
        by_member_fid=by_member_fid,
    )

    # Apply decision overlay -> post-override 75/51
    post_override_flags = pre_override_flags + override_flags
    kept_post, summary_post = review_families(all_families, post_override_flags)
    if summary_post != decision.get("conservative"):
        raise ValueError(
            f"Post-override summary mismatch against decision JSON: {summary_post} != {decision.get('conservative')}"
        )
    if (
        summary_post["families"] != 214
        or summary_post["rows"] != 238
        or summary_post["excluded_families"] != 161
        or summary_post["quarantined_families"] != 35
        or summary_post["eligible"] != {"algo_unit": 75, "context_unit": 51}
        or summary_post["deficits"] != {"algo_unit": 25, "context_unit": 49}
    ):
        raise ValueError(f"Unexpected post-override conservative summary: {summary_post}")

    surv_algo_fams = sorted(
        fam["family_id"] for fam in kept_post if fam["track"] == "algo_unit" and fam["eligible_for_holdout"]
    )
    surv_ctx_fams = sorted(
        fam["family_id"] for fam in kept_post if fam["track"] == "context_unit" and fam["eligible_for_holdout"]
    )
    algo_hash = _id_list_sha256(surv_algo_fams)
    ctx_hash = _id_list_sha256(surv_ctx_fams)
    if algo_hash != SURVIVING_75_ALGO_FAMILIES_SHA256 or algo_hash != decision.get("surviving_algo_families_sha256"):
        raise ValueError(f"Surviving 75 algo families digest mismatch: {algo_hash}")
    if ctx_hash != SURVIVING_51_CTX_FAMILIES_SHA256 or ctx_hash != decision.get("surviving_context_families_sha256"):
        raise ValueError(f"Surviving 51 context families digest mismatch: {ctx_hash}")

    kept_fids = {fam["family_id"] for fam in kept_post}
    blocked_fids = {fam["family_id"] for fam in all_families} - kept_fids
    filtered = filter_blocked_records(combined_sft, combined_rl, combined_repairs, blocked_fids)
    check_pairs(**filtered)
    if any(r["family_id"] in blocked_fids for k in ("sft", "rl", "repairs") for r in filtered[k]):
        raise ValueError("Blocked family leaked into filtered post-Batch-9 records")
    if len(filtered["sft"]) != 238 or len(filtered["rl"]) != 238 or len(filtered["repairs"]) != 31:
        raise ValueError(
            f"Unexpected filtered post-Batch-9 counts: "
            f"{len(filtered['sft'])}/{len(filtered['rl'])}/{len(filtered['repairs'])}"
        )

    # Identify exact pending training-only families (85 families, 108 members, 31 repair links)
    # Non-eligible kept families = 88 total; 3 are the earlier Batch 2/3 retains (000701/000709/000751).
    prior_retain_fids = {
        fam["family_id"]
        for fam in kept_post
        if not fam["eligible_for_holdout"]
        and any(m["id"] in PRIOR_BATCH23_RETAIN_IDS for m in fam["members"])
    }
    if len(prior_retain_fids) != 3:
        raise ValueError(f"Expected 3 prior Batch 2/3 retain families, found {len(prior_retain_fids)}")

    pending_families = [
        fam
        for fam in kept_post
        if not fam["eligible_for_holdout"] and fam["family_id"] not in prior_retain_fids
    ]
    pending_family_ids = sorted(fam["family_id"] for fam in pending_families)
    pending_member_ids = sorted(m["id"] for fam in pending_families for m in fam["members"])
    pending_fids_set = set(pending_family_ids)
    pending_repairs = [r for r in filtered["repairs"] if r["family_id"] in pending_fids_set]

    pend_fam_hash = _id_list_sha256(pending_family_ids)
    pend_mem_hash = _id_list_sha256(pending_member_ids)
    expected_pend = decision.get("pending_training_only_review") or {}
    if (
        len(pending_family_ids) != 85
        or len(pending_member_ids) != 108
        or len(pending_repairs) != 31
        or pend_fam_hash != PENDING_85_FAMILIES_SHA256
        or pend_fam_hash != expected_pend.get("family_ids_sha256")
        or pend_mem_hash != PENDING_108_MEMBERS_SHA256
        or pend_mem_hash != expected_pend.get("member_ids_sha256")
    ):
        raise ValueError(
            f"Pending training-only set mismatch: fams={len(pending_family_ids)} ({pend_fam_hash}), "
            f"members={len(pending_member_ids)} ({pend_mem_hash}), repairs={len(pending_repairs)}"
        )

    return {
        "checkpoint9_snapshot": snap9_info,
        "checkpoint8_snapshot": ov8["checkpoint8_snapshot"],
        "checkpoint7_stage1_snapshot": ov8["checkpoint7_stage1_snapshot"],
        "checkpoint6_snapshot": ov8["checkpoint6_snapshot"],
        "frozen_rules": ov8["frozen_rules"],
        "decision_sha256": decision_sha,
        "pre_override_conservative": summary_pre,
        "conservative": summary_post,
        "surviving_75_algo_families_sha256": algo_hash,
        "surviving_51_context_families_sha256": ctx_hash,
        "filtered_conservative_counts": {
            "sft": len(filtered["sft"]),
            "rl": len(filtered["rl"]),
            "repairs": len(filtered["repairs"]),
        },
        "pending_training_only": {
            "families": len(pending_family_ids),
            "members": len(pending_member_ids),
            "repair_links": len(pending_repairs),
            "family_ids_sha256": pend_fam_hash,
            "member_ids_sha256": pend_mem_hash,
            "prior_retain_family_ids": sorted(prior_retain_fids),
        },
        "pending_families": pending_families,
        "pending_repairs": pending_repairs,
        "kept_families": kept_post,
        "all_families": all_families,
        "all_conservative_flags": post_override_flags,
        "pairs": {"sft": combined_sft, "rl": combined_rl, "repairs": combined_repairs},
        "filtered_pairs": filtered,
        "batch9_report": replayed_report,
        "batch9_ledger": read(work9 / B9_BUDGET_FILE),
    }


def _strip_marker(stdout: str) -> str:
    lines = [ln for ln in stdout.splitlines() if ln.strip() != UNIT_PASS_MARKER]
    return "\n".join(lines).strip()


def replay_batch9_all_four(
    *,
    base: Path = BASE,
    stage_dir: Path | None = None,
) -> dict[str, Any]:
    """Replay all 4 Batch 9 suites and saved probes twice in isolated Docker Swift 5 -Onone."""
    work9 = stage_dir if stage_dir is not None else (base / "batch9")
    b9_sft_by_id = {r["id"]: r for r in _read_jsonl(work9 / B9_SFT_FILE)}
    b9_rev_by_id = {r["id"]: r for r in _read_jsonl(work9 / B9_REVIEW_FILE)}

    if tuple(sorted(b9_sft_by_id)) != BATCH9_ALL_4_IDS or tuple(sorted(b9_rev_by_id)) != BATCH9_ALL_4_IDS:
        raise ValueError(f"Expected exact 4 Batch 9 rows {BATCH9_ALL_4_IDS}, got {sorted(b9_sft_by_id)}")

    results: dict[str, Any] = {}
    with CompilePool(workers=2, image=IMAGE) as pool:
        for rid in BATCH9_ALL_4_IDS:
            row = b9_sft_by_id[rid]
            rev = b9_rev_by_id[rid]
            if rev.get("source_sha256") != fingerprint(row):
                raise ValueError(f"Stale source_sha256 on Batch 9 review for {rid}")
            solution = extract_code(row["assistant"])
            ctx_raw = row.get("context", "")
            ctx_str = "" if not ctx_raw or ctx_raw.strip().upper() == "NONE" else ctx_raw

            # 1. Original suite x2 (named args)
            orig_src = assemble_unit_test_swift(
                solution=solution, tests=row["tests"], context=ctx_str
            )
            orig_comp = pool.compile(orig_src, flags=FLAGS_SWIFT5)
            if not orig_comp.ok:
                cleanup_job(orig_comp.job_dir)
                raise RuntimeError(f"Original suite compile error for {rid}: {orig_comp.stderr[:400]}")
            orig_codes: list[int] = []
            try:
                for _ in range(2):
                    rr = run_binary(orig_comp.job_dir, image=IMAGE, run_timeout_s=5)
                    orig_codes.append(rr.exit_code)
                    if rr.status != "ok" or UNIT_PASS_MARKER not in rr.stdout:
                        raise RuntimeError(f"Original suite failed for {rid}: {rr.status} {rr.stderr[:200]}")
            finally:
                cleanup_job(orig_comp.job_dir)

            # 2. Saved boundary probe x2 (named args)
            probe_src = assemble_unit_test_swift(
                solution=solution, tests=rev["probe"], context=ctx_str
            )
            probe_comp = pool.compile(probe_src, flags=FLAGS_SWIFT5)
            if not probe_comp.ok:
                cleanup_job(probe_comp.job_dir)
                raise RuntimeError(f"Saved probe compile error for {rid}: {probe_comp.stderr[:400]}")
            probe_codes: list[int] = []
            probe_stdouts: list[str] = []
            try:
                for _ in range(2):
                    rr = run_binary(probe_comp.job_dir, image=IMAGE, run_timeout_s=5)
                    probe_codes.append(rr.exit_code)
                    probe_stdouts.append(_strip_marker(rr.stdout))
                    if rr.status != "ok" or UNIT_PASS_MARKER not in rr.stdout:
                        raise RuntimeError(f"Saved probe failed for {rid}: {rr.status} {rr.stderr[:200]}")
            finally:
                cleanup_job(probe_comp.job_dir)

            expected = rev["expected_stdout"]
            if orig_codes != [0, 0] or probe_codes != [0, 0]:
                raise RuntimeError(f"Unexpected exit codes for {rid}: orig={orig_codes}, probe={probe_codes}")
            if probe_stdouts != [expected, expected] or probe_stdouts != rev["observed_stdout"]:
                raise RuntimeError(
                    f"Saved probe stdout mismatch for {rid}: {probe_stdouts!r} != {expected!r}"
                )

            results[rid] = {
                "track": row["track"],
                "category": row["category"],
                "family_id": row["family_id"],
                "historical_decision": rev["decision"],
                "post_override_decision": "quarantine" if rid == "r4_q2_001624" else rev["decision"],
                "original_exit_codes": orig_codes,
                "probe_exit_codes": probe_codes,
                "expected_stdout": expected,
                "observed_stdout": probe_stdouts,
                "exact_match": True,
            }
    return results


if __name__ == "__main__":
    import sys

    if "--controls-only" in sys.argv:
        print(json.dumps(replay_batch9_all_four(), indent=2))
        raise SystemExit(0)

    check_ov = "--check-overlaps" in sys.argv
    ov = validate_checkpoint9_decision_overlay(check_overlaps=check_ov)
    out: dict[str, Any] = {
        "checkpoint9_snapshot": ov["checkpoint9_snapshot"],
        "decision_sha256": ov["decision_sha256"],
        "pre_override_conservative": ov["pre_override_conservative"],
        "conservative": ov["conservative"],
        "surviving_75_algo_families_sha256": ov["surviving_75_algo_families_sha256"],
        "surviving_51_context_families_sha256": ov["surviving_51_context_families_sha256"],
        "filtered_conservative_counts": ov["filtered_conservative_counts"],
        "pending_training_only": ov["pending_training_only"],
    }
    if "--replay-controls" in sys.argv:
        out["controls_replay"] = replay_batch9_all_four()
    print(json.dumps(out, indent=2))
