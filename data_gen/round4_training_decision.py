"""Fail-closed Round 4 §2 training supply decision verifier and 4-row Docker probe replay.

Strictly $0 offline:
- Pins Checkpoint 9 control, the 5-file historical training audit manifest (`5d10f744...`),
  and Astra's training supply decision (`results/round4_s2_training_supply_decision.json`,
  `06c42904...`).
- Validates all 85 audited families, 108 member fingerprints, 31 repair links (24 untrimmed
  no-op pairs + 7 excluded parents), and reproduces both inventory rows in exact order:
    1. Historical audit: 132 kept families, 134 SFT/RL pairs, 0 repairs, 233 excluded,
       45 quarantined, 75/51 eligible, 6 training-only families / 7 pairs.
    2. After review: 130 kept families, 131 SFT/RL pairs, 0 repairs, 235 excluded,
       45 quarantined, 75/51 eligible, 4 training-only families / 4 pairs
       (`r4_q2_000018`, `r4_q2_000701`, `r4_q2_000709`, `r4_q2_000751`).
- Confirms zero sibling leakage (including `r4_b2_0073` blocked with `r4_b2_0006`), pair
  integrity, and unchanged 75/51 survivor hashes (`7f4925c5...` / `1e365936...`).
- Replays all 4 original suites and 4 review probes twice in isolated Docker Swift 5 `-Onone`
  with exact exit codes and stdout checks.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from data_gen.dedup import file_sha256
from data_gen.round3_deepseek_synth import FLAGS_SWIFT5
from data_gen.round4_batch5 import IMAGE, fingerprint, read
from data_gen.round4_batch6 import BASE
from data_gen.round4_batch9_control import SURVIVING_75_ALGO_FAMILIES_SHA256
from data_gen.round4_checkpoint6_review import filter_blocked_records
from data_gen.round4_checkpoint9_control import (
    BATCH9_DECISION_SHA256,
    PENDING_85_FAMILIES_SHA256,
    PENDING_108_MEMBERS_SHA256,
    PRIOR_BATCH23_RETAIN_IDS,
    SNAP9_MANIFEST_SHA256,
    SURVIVING_51_CTX_FAMILIES_SHA256,
    _strip_marker,
    validate_checkpoint9_decision_overlay,
)
from data_gen.round4_context_audit import _id_list_sha256
from data_gen.round4_lineage import _audit_overlaps, _read_jsonl
from data_gen.round4_quality import ROOT, check_pairs, review_families
from data_gen.round4_training_audit import AUDIT_DIR, validate_training_audit
from eval.benchmarks import extract_code
from eval.sandbox import CompilePool, cleanup_job, run_binary
from scripts.colab_phase1_data import UNIT_PASS_MARKER, assemble_unit_test_swift

TRAINING_AUDIT_MANIFEST_SHA256 = (
    "5d10f74444454be4c4469d3f5e53d22563ea60876bfe3537c91b0a9fd379eb74"
)
TRAINING_SUPPLY_DECISION_FILE = ROOT / "results/round4_s2_training_supply_decision.json"
TRAINING_SUPPLY_DECISION_SHA256 = (
    "06c42904d8b58850b67faef065f498d7e139112bf80567614dd27dd88c170298"
)
EXPECTED_AUDIT_FILES: frozenset[str] = frozenset({
    "training_audit_docker_probes.jsonl",
    "training_audit_families.jsonl",
    "training_audit_members.jsonl",
    "training_audit_repairs.jsonl",
    "training_audit_summary.json",
})
EXPECTED_TRAINING_ONLY_IDS: tuple[str, ...] = (
    "r4_q2_000018",
    "r4_q2_000701",
    "r4_q2_000709",
    "r4_q2_000751",
)


def validate_training_supply_decision(
    *,
    base: Path = BASE,
    audit_dir: Path = AUDIT_DIR,
    decision_path: Path = TRAINING_SUPPLY_DECISION_FILE,
    verify_pinned_audit_sha: bool = True,
    verify_pinned_decision_sha: bool = True,
    check_overlaps: bool = False,
) -> dict[str, Any]:
    """Fail-closed verification of Checkpoint 9 -> historical training audit -> Astra decision."""
    # 1. Verify historical 5-file audit manifest and base Checkpoint 9 control
    manifest_path = audit_dir / "sha256.json"
    if not manifest_path.exists():
        raise ValueError(f"Missing training audit manifest: {manifest_path}")
    audit_manifest_sha = file_sha256(manifest_path)
    if verify_pinned_audit_sha and audit_manifest_sha != TRAINING_AUDIT_MANIFEST_SHA256:
        raise ValueError(
            f"Training audit manifest digest mismatch: "
            f"{audit_manifest_sha} != {TRAINING_AUDIT_MANIFEST_SHA256}"
        )
    audit_manifest: dict[str, str] = read(manifest_path)
    if set(audit_manifest) != EXPECTED_AUDIT_FILES:
        raise ValueError(
            f"Training audit manifest file set mismatch: {sorted(audit_manifest)} != {sorted(EXPECTED_AUDIT_FILES)}"
        )

    audit_info = validate_training_audit(base=base, audit_dir=audit_dir)
    ov = validate_checkpoint9_decision_overlay(base=base, check_overlaps=check_overlaps)

    sft_by_id = {r["id"]: r for r in ov["pairs"]["sft"]}
    rl_by_id = {r["id"]: r for r in ov["pairs"]["rl"]}
    rep_by_id = {r["id"]: r for r in ov["pairs"]["repairs"]}
    pending_rep_by_id = {r["id"]: r for r in ov["pending_repairs"]}
    by_member_fid = {m["id"]: f["family_id"] for f in ov["all_families"] for m in f["members"]}

    # 2. Validate audited families, members (fingerprints + uniqueness), and repair links
    audit_fams = _read_jsonl(audit_dir / "training_audit_families.jsonl")
    audit_mems = _read_jsonl(audit_dir / "training_audit_members.jsonl")
    audit_reps = _read_jsonl(audit_dir / "training_audit_repairs.jsonl")

    seen_fids: set[str] = set()
    audit_fam_by_id: dict[str, dict[str, Any]] = {}
    for fam in audit_fams:
        fid = fam["family_id"]
        if fid in seen_fids:
            raise ValueError(f"Duplicate family_id in training_audit_families.jsonl: {fid}")
        seen_fids.add(fid)
        audit_fam_by_id[fid] = fam

    seen_mids: set[str] = set()
    audit_mem_by_id: dict[str, dict[str, Any]] = {}
    for mem in audit_mems:
        mid = mem["id"]
        if mid in seen_mids:
            raise ValueError(f"Duplicate member id in training_audit_members.jsonl: {mid}")
        seen_mids.add(mid)
        if mid not in sft_by_id or mid not in rl_by_id:
            raise ValueError(f"Audited member {mid} missing from Checkpoint 9 SFT/RL pairs")
        row = sft_by_id[mid]
        if mem.get("source_sha256") != fingerprint(row):
            raise ValueError(f"Stale source_sha256 in training_audit_members.jsonl for {mid}")
        if mem.get("family_id") != by_member_fid.get(mid):
            raise ValueError(f"Family mismatch for audited member {mid}")
        audit_mem_by_id[mid] = mem

    seen_rids: set[str] = set()
    untrimmed_noop_count = 0
    for rep in audit_reps:
        rid = rep["id"]
        if rid in seen_rids:
            raise ValueError(f"Duplicate repair id in training_audit_repairs.jsonl: {rid}")
        seen_rids.add(rid)
        if rid not in pending_rep_by_id or rid not in rep_by_id:
            raise ValueError(f"Audited repair {rid} missing from pending Checkpoint 9 repairs")
        raw_rep = pending_rep_by_id[rid]
        if rep.get("family_id") != raw_rep.get("family_id") or rep.get("parent_id") != raw_rep.get("parent_id"):
            raise ValueError(f"Repair link mismatch for {rid}")
        if raw_rep.get("parent_id") not in sft_by_id:
            raise ValueError(f"Repair {rid} references unknown parent_id {raw_rep.get('parent_id')!r}")
        untrimmed_noop = (raw_rep.get("broken_solution") or "") == (raw_rep.get("repaired_solution") or "")
        if untrimmed_noop != bool(rep.get("noop_identical_solution")):
            raise ValueError(f"Untrimmed no-op status mismatch for repair {rid}")
        if untrimmed_noop:
            untrimmed_noop_count += 1
        elif rep.get("parent_family_decision") != "exclude":
            raise ValueError(f"Non-noop repair {rid} does not belong to an excluded parent family")

    if len(seen_fids) != 85 or len(seen_mids) != 108 or len(seen_rids) != 31:
        raise ValueError(f"Unexpected unique audit counts: {len(seen_fids)}/{len(seen_mids)}/{len(seen_rids)}")
    if untrimmed_noop_count != 24:
        raise ValueError(f"Expected 24 untrimmed no-op repairs, found {untrimmed_noop_count}")

    # 3. Reproduce Row 1 (Historical audit inventory: 132/134/0/233/45, 75/51, 6/7)
    audit_flags = [
        {"id": r["member_ids"][0], "family_id": r["family_id"], "decision": r["family_decision"]}
        for r in audit_fams
        if r["family_decision"] in ("exclude", "quarantine")
    ]
    flags_after_audit = list(ov["all_conservative_flags"]) + audit_flags
    kept_after_audit, summary_after_audit = review_families(ov["all_families"], flags_after_audit)
    if (
        summary_after_audit["families"] != 132
        or summary_after_audit["rows"] != 134
        or summary_after_audit["excluded_families"] != 233
        or summary_after_audit["quarantined_families"] != 45
        or summary_after_audit["eligible"] != {"algo_unit": 75, "context_unit": 51}
    ):
        raise ValueError(f"Historical audit inventory mismatch: {summary_after_audit}")

    kept_audit_fids = {f["family_id"] for f in kept_after_audit}
    blocked_audit_fids = {f["family_id"] for f in ov["all_families"]} - kept_audit_fids
    filtered_after_audit = filter_blocked_records(
        ov["pairs"]["sft"], ov["pairs"]["rl"], ov["pairs"]["repairs"], blocked_audit_fids
    )
    check_pairs(**filtered_after_audit)
    if (
        len(filtered_after_audit["sft"]) != 134
        or len(filtered_after_audit["rl"]) != 134
        or len(filtered_after_audit["repairs"]) != 0
    ):
        raise ValueError(f"Historical audit filtered pair mismatch: { {k: len(v) for k, v in filtered_after_audit.items()} }")

    audit_train_only_fams = [f for f in kept_after_audit if not f["eligible_for_holdout"]]
    audit_train_only_ids = sorted(m["id"] for f in audit_train_only_fams for m in f["members"])
    if len(audit_train_only_fams) != 6 or len(audit_train_only_ids) != 7:
        raise ValueError(
            f"Expected 6 training-only families / 7 pairs after audit, got "
            f"{len(audit_train_only_fams)} / {len(audit_train_only_ids)}"
        )

    # 4. Pin and validate Astra's training supply decision overlay
    if not decision_path.exists():
        raise ValueError(f"Missing training supply decision file: {decision_path}")
    decision_sha = file_sha256(decision_path)
    if verify_pinned_decision_sha and decision_sha != TRAINING_SUPPLY_DECISION_SHA256:
        raise ValueError(
            f"Training supply decision digest mismatch: {decision_sha} != {TRAINING_SUPPLY_DECISION_SHA256}"
        )
    decision: dict[str, Any] = read(decision_path)

    if decision.get("checkpoint9_manifest_sha256") != SNAP9_MANIFEST_SHA256:
        raise ValueError("Decision checkpoint9_manifest_sha256 mismatch")
    if decision.get("batch9_decision_sha256") != BATCH9_DECISION_SHA256:
        raise ValueError("Decision batch9_decision_sha256 mismatch")
    if decision.get("training_audit_manifest_sha256") != audit_manifest_sha:
        raise ValueError("Decision training_audit_manifest_sha256 mismatch")
    if decision.get("image") != IMAGE or list(decision.get("flags", [])) != list(FLAGS_SWIFT5):
        raise ValueError("Decision sandbox image/flags mismatch")

    changes = decision.get("changes")
    if not isinstance(changes, list) or not changes:
        raise ValueError("Decision 'changes' must be a non-empty list")

    seen_change_ids: set[str] = set()
    fid_change_decisions: dict[str, str] = {}
    decision_flags: list[dict[str, Any]] = []
    for ch in changes:
        if not isinstance(ch, dict):
            raise ValueError(f"Invalid change entry: {ch!r}")
        rid = ch.get("id")
        if not isinstance(rid, str) or not rid:
            raise ValueError(f"Missing id in decision change: {ch!r}")
        if rid in seen_change_ids:
            raise ValueError(f"Duplicate change id in training supply decision: {rid}")
        seen_change_ids.add(rid)
        if rid not in audit_mem_by_id:
            raise ValueError(f"Decision change references non-audited id: {rid}")
        row = sft_by_id[rid]
        expected_fid = by_member_fid[rid]
        if ch.get("family_id") != expected_fid or ch.get("family_id") != audit_mem_by_id[rid]["family_id"]:
            raise ValueError(f"Decision family_id mismatch for {rid}")
        if ch.get("source_sha256") != fingerprint(row):
            raise ValueError(f"Stale source_sha256 in training supply decision for {rid}")
        if ch.get("prior") != audit_fam_by_id[expected_fid]["family_decision"]:
            raise ValueError(f"Decision prior mismatch for {rid}")
        new_dec = ch.get("decision")
        if new_dec not in ("exclude", "quarantine") or new_dec == ch.get("prior"):
            raise ValueError(f"Invalid or no-op decision for {rid}: {new_dec!r}")
        if not isinstance(ch.get("reason"), str) or not ch["reason"].strip():
            raise ValueError(f"Missing reason for {rid}")
        prev_dec = fid_change_decisions.get(expected_fid)
        if prev_dec is not None and prev_dec != new_dec:
            raise ValueError(f"Conflicting decisions for family {expected_fid}")
        fid_change_decisions[expected_fid] = new_dec
        decision_flags.append({"id": rid, "family_id": expected_fid, "decision": new_dec})

    probes = decision.get("review_probes")
    if not isinstance(probes, list) or len(probes) != 4:
        raise ValueError(f"Expected 4 review_probes in decision, got {len(probes) if isinstance(probes, list) else type(probes)}")
    seen_probe_ids: set[str] = set()
    for p in probes:
        pid = p.get("id")
        if not isinstance(pid, str) or pid in seen_probe_ids:
            raise ValueError(f"Missing or duplicate probe id: {pid!r}")
        seen_probe_ids.add(pid)
        if pid not in sft_by_id or pid not in audit_mem_by_id:
            raise ValueError(f"Probe references unknown/non-audited id: {pid}")
        row = sft_by_id[pid]
        if p.get("family_id") != by_member_fid[pid]:
            raise ValueError(f"Probe family_id mismatch for {pid}")
        if p.get("source_sha256") != fingerprint(row):
            raise ValueError(f"Stale probe source_sha256 for {pid}")
        if not isinstance(p.get("probe"), str) or not p["probe"].strip():
            raise ValueError(f"Missing probe source for {pid}")
        for k in ("original_exit_codes", "probe_exit_codes", "observed_stdout"):
            vals = p.get(k)
            if not isinstance(vals, list) or len(vals) != 2:
                raise ValueError(f"Probe field {k} must have 2 runs for {pid}")

    # 5. Reproduce Row 2 (After review: 130/131/0/235/45, 75/51, 4/4)
    flags_after_review = flags_after_audit + decision_flags
    kept_after_review, summary_after_review = review_families(ov["all_families"], flags_after_review)
    if summary_after_review != decision.get("conservative"):
        raise ValueError(
            f"Post-review conservative summary mismatch: {summary_after_review} != {decision.get('conservative')}"
        )
    if (
        summary_after_review["families"] != 130
        or summary_after_review["rows"] != 131
        or summary_after_review["excluded_families"] != 235
        or summary_after_review["quarantined_families"] != 45
        or summary_after_review["eligible"] != {"algo_unit": 75, "context_unit": 51}
        or summary_after_review["deficits"] != {"algo_unit": 25, "context_unit": 49}
    ):
        raise ValueError(f"Unexpected post-review inventory: {summary_after_review}")

    surv_algo = _id_list_sha256(
        sorted(f["family_id"] for f in kept_after_review if f["track"] == "algo_unit" and f["eligible_for_holdout"])
    )
    surv_ctx = _id_list_sha256(
        sorted(f["family_id"] for f in kept_after_review if f["track"] == "context_unit" and f["eligible_for_holdout"])
    )
    if (
        surv_algo != SURVIVING_75_ALGO_FAMILIES_SHA256
        or surv_algo != decision.get("surviving_algo_families_sha256")
        or surv_ctx != SURVIVING_51_CTX_FAMILIES_SHA256
        or surv_ctx != decision.get("surviving_context_families_sha256")
    ):
        raise ValueError("Surviving 75/51 holdout family hashes changed after review decision!")

    kept_review_fids = {f["family_id"] for f in kept_after_review}
    blocked_review_fids = {f["family_id"] for f in ov["all_families"]} - kept_review_fids
    filtered_after_review = filter_blocked_records(
        ov["pairs"]["sft"], ov["pairs"]["rl"], ov["pairs"]["repairs"], blocked_review_fids
    )
    check_pairs(**filtered_after_review)
    filtered_counts = {k: len(v) for k, v in filtered_after_review.items()}
    if filtered_counts != decision.get("filtered_counts") or filtered_counts != {"sft": 131, "rl": 131, "repairs": 0}:
        raise ValueError(f"Post-review filtered pair count mismatch: {filtered_counts}")

    # Whole-family isolation check: zero blocked families or siblings in SFT/RL/repairs
    for split_name in ("sft", "rl", "repairs"):
        leaked = [r["id"] for r in filtered_after_review[split_name] if r["family_id"] in blocked_review_fids]
        if leaked:
            raise ValueError(f"Blocked family leaked into post-review {split_name}: {leaked}")
    for must_block_id in ("r4_b3_0019", "r4_b2_0006", "r4_b2_0073"):
        if any(r["id"] == must_block_id for k in ("sft", "rl") for r in filtered_after_review[k]):
            raise ValueError(f"Excluded member/sibling {must_block_id} leaked into filtered output!")

    review_train_only_fams = [f for f in kept_after_review if not f["eligible_for_holdout"]]
    review_train_only_ids = sorted(m["id"] for f in review_train_only_fams for m in f["members"])
    if (
        len(review_train_only_fams) != 4
        or tuple(review_train_only_ids) != EXPECTED_TRAINING_ONLY_IDS
        or review_train_only_ids != decision.get("training_only_ids")
    ):
        raise ValueError(f"Post-review training-only IDs mismatch: {review_train_only_ids}")
    if not PRIOR_BATCH23_RETAIN_IDS.issubset(set(review_train_only_ids)):
        raise ValueError("Prior Batch 2/3 retains not preserved after review!")

    train_only_by_track = {
        "algo_unit": sum(1 for f in review_train_only_fams if f["track"] == "algo_unit"),
        "context_unit": sum(1 for f in review_train_only_fams if f["track"] == "context_unit"),
    }
    if train_only_by_track != {"algo_unit": 1, "context_unit": 3}:
        raise ValueError(f"Unexpected training-only track breakdown: {train_only_by_track}")

    if check_overlaps:
        _audit_overlaps(ov["pairs"]["sft"])

    return {
        "checkpoint9_manifest_sha256": ov["checkpoint9_snapshot"]["manifest_sha256"],
        "batch9_decision_sha256": ov["decision_sha256"],
        "training_audit_manifest_sha256": audit_manifest_sha,
        "training_supply_decision_sha256": decision_sha,
        "audit_verified_files": audit_info["verified_files"],
        "untrimmed_noop_repairs": untrimmed_noop_count,
        "audit_conservative": summary_after_audit,
        "audit_filtered_counts": {k: len(v) for k, v in filtered_after_audit.items()},
        "audit_training_only": {
            "families": len(audit_train_only_fams),
            "pairs": len(audit_train_only_ids),
            "ids": audit_train_only_ids,
        },
        "after_review_conservative": summary_after_review,
        "after_review_filtered_counts": filtered_counts,
        "after_review_training_only": {
            "families": len(review_train_only_fams),
            "pairs": len(review_train_only_ids),
            "by_track": train_only_by_track,
            "ids": review_train_only_ids,
        },
        "surviving_75_algo_families_sha256": surv_algo,
        "surviving_51_context_families_sha256": surv_ctx,
        "zero_sibling_leakage": True,
        "review_probes": probes,
        "all_sft_rows": ov["pairs"]["sft"],
        "all_rl_rows": ov["pairs"]["rl"],
        "all_repairs": ov["pairs"]["repairs"],
        "all_families": ov["all_families"],
        "flags_after_review": flags_after_review,
        "kept_after_review": kept_after_review,
        "filtered_after_review": filtered_after_review,
    }


def replay_training_supply_decision_probes(
    *,
    base: Path = BASE,
    audit_dir: Path = AUDIT_DIR,
    decision_path: Path = TRAINING_SUPPLY_DECISION_FILE,
) -> dict[str, Any]:
    """Replay all 4 original suites and 4 review probes twice in isolated Docker Swift 5 -Onone."""
    bound = validate_training_supply_decision(
        base=base, audit_dir=audit_dir, decision_path=decision_path
    )
    sft_by_id = {r["id"]: r for r in bound["all_sft_rows"]}
    probes = bound["review_probes"]

    results: list[dict[str, Any]] = []
    with CompilePool(workers=2, image=IMAGE) as pool:
        for p in probes:
            rid = p["id"]
            row = sft_by_id[rid]
            solution = extract_code(row["assistant"])
            ctx_raw = row.get("context", "")
            ctx_str = "" if not ctx_raw or ctx_raw.strip().upper() == "NONE" else ctx_raw

            # 1. Original suite x2
            orig_src = assemble_unit_test_swift(
                solution=solution, tests=row["tests"], context=ctx_str
            )
            orig_comp = pool.compile(orig_src, flags=FLAGS_SWIFT5)
            if not orig_comp.ok:
                cleanup_job(orig_comp.job_dir)
                raise RuntimeError(f"Original suite compile failed for {rid}: {orig_comp.stderr[:400]}")
            orig_codes: list[int] = []
            try:
                for _ in range(2):
                    rr = run_binary(orig_comp.job_dir, image=IMAGE, run_timeout_s=5)
                    orig_codes.append(rr.exit_code)
                    if rr.status != "ok" or UNIT_PASS_MARKER not in rr.stdout:
                        raise RuntimeError(f"Original suite failed for {rid}: {rr.status} {rr.stderr[:200]}")
            finally:
                cleanup_job(orig_comp.job_dir)

            # 2. Review probe x2
            probe_src = assemble_unit_test_swift(
                solution=solution, tests=p["probe"], context=ctx_str
            )
            probe_comp = pool.compile(probe_src, flags=FLAGS_SWIFT5)
            if not probe_comp.ok:
                cleanup_job(probe_comp.job_dir)
                raise RuntimeError(f"Review probe compile failed for {rid}: {probe_comp.stderr[:400]}")
            probe_codes: list[int] = []
            probe_stdouts: list[str] = []
            try:
                for _ in range(2):
                    rr = run_binary(probe_comp.job_dir, image=IMAGE, run_timeout_s=5)
                    probe_codes.append(rr.exit_code)
                    probe_stdouts.append(_strip_marker(rr.stdout))
            finally:
                cleanup_job(probe_comp.job_dir)

            if (
                orig_codes != p["original_exit_codes"]
                or probe_codes != p["probe_exit_codes"]
                or probe_stdouts != p["observed_stdout"]
            ):
                raise RuntimeError(
                    f"Replay mismatch for {rid}: "
                    f"orig={orig_codes} vs {p['original_exit_codes']}, "
                    f"probe={probe_codes} vs {p['probe_exit_codes']}, "
                    f"stdout={probe_stdouts!r} vs {p['observed_stdout']!r}"
                )

            results.append({
                "id": rid,
                "family_id": p["family_id"],
                "source_sha256": p["source_sha256"],
                "probe": p["probe"],
                "original_exit_codes": orig_codes,
                "probe_exit_codes": probe_codes,
                "observed_stdout": probe_stdouts,
                "exact_match": True,
            })

    return {
        "image": IMAGE,
        "flags": list(FLAGS_SWIFT5),
        "replayed_count": len(results),
        "all_exact_match": all(r["exact_match"] for r in results),
        "probes": results,
    }


if __name__ == "__main__":
    import sys

    if "--replay" in sys.argv:
        print(json.dumps(replay_training_supply_decision_probes(), indent=2))
    else:
        bound = validate_training_supply_decision(check_overlaps="--check-overlaps" in sys.argv)
        summary = {
            k: v
            for k, v in bound.items()
            if k not in ("review_probes", "all_sft_rows", "all_rl_rows", "all_repairs", "all_families", "flags_after_review", "kept_after_review", "filtered_after_review")
        }
        print(json.dumps(summary, indent=2))
