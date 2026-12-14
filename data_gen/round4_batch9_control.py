"""Fail-closed control verification and 6-control Docker replay for Round 4 §2 Batch 9.

Verifies:
- 21-file manifest in `data/synth/round4/checkpoint8_snapshot/` (`c31a8b49...`) against
  both snapshot and `data/synth/round4/batch8/` working copies.
- All prior layers via `validate_batch7_stage1_decision_overlay()` (23-file Stage 1 snapshot,
  38-file Checkpoint 6 snapshot, frozen rules 0/0/0 sealed locked, Batch 5/6/Stage 1 stops).
- Batch 8 terminal stop (`duplicate_limit`, 48/120 attempted, 72 untouched, `next_dispatch=0`),
  exact replay of `r4_batch8_report.json` (75/49), and ledger `$2.097725606`.
- Full-corpus reclustering (434 SFT rows) before applying prior conservative blocks + Batch 8
  reviews -> exact 75/49 eligible counts, both surviving family digests (`7f4925c5...` and
  `b483aab7...`), filtered conservative pairs (236 SFT / 236 RL / 31 repairs), and optional
  0-overlap audit across all 434 rows.
- 2x isolated Docker Swift 5 `-Onone` replay of all six accepted Batch 8 controls (original
  suites x2 + saved boundary probes x2) using named arguments for `assemble_unit_test_swift`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from data_gen.dedup import file_sha256
from data_gen.round3_deepseek_synth import FLAGS_SWIFT5
from data_gen.round4_batch5 import IMAGE, read
from data_gen.round4_batch6 import BASE
from data_gen.round4_batch8 import (
    BUDGET_FILE as B8_BUDGET_FILE,
    REPORT_FILE as B8_REPORT_FILE,
    REVIEW_FILE as B8_REVIEW_FILE,
    RL_FILE as B8_RL_FILE,
    SFT_FILE as B8_SFT_FILE,
    STAGE_DIR as B8_STAGE_DIR,
    STOP_FILE as B8_STOP_FILE,
    inspect as inspect_batch8,
)
from data_gen.round4_batch8_control import (
    validate_batch7_stage1_decision_overlay,
)
from data_gen.round4_checkpoint6_review import filter_blocked_records
from data_gen.round4_context_audit import _id_list_sha256
from data_gen.round4_lineage import _audit_overlaps, _read_jsonl
from data_gen.round4_quality import check_pairs, review_families
from data_gen.round4_split import cluster_candidate_families
from eval.benchmarks import extract_code
from eval.sandbox import CompilePool, cleanup_job, run_binary
from scripts.colab_phase1_data import UNIT_PASS_MARKER, assemble_unit_test_swift

SNAP8_DIR = BASE / "checkpoint8_snapshot"
SNAP8_MANIFEST_SHA256 = "c31a8b4980b6723d589bfac6efb2b33b31d8e9b5b76f1e8ca28373b12ed05cc3"
BATCH8_FINAL_USD = 2.097725606
SURVIVING_75_ALGO_FAMILIES_SHA256 = "7f4925c57d3bfa8ced3ca42a80702c42f7076febd8920726422a332314e10509"
SURVIVING_49_CTX_FAMILIES_SHA256 = "b483aab77b057dbfe64075f733d1c07f7636b3574abd0bbf9bcf994d102444f5"
ACCEPTED_BATCH8_IDS: tuple[str, ...] = (
    "r4_q2_001502",
    "r4_q2_001516",
    "r4_q2_001525",
    "r4_q2_001526",
    "r4_q2_001541",
    "r4_q2_001544",
)


def verify_checkpoint8_snapshot(
    base: Path = BASE,
    stage_dir: Path | None = None,
) -> dict[str, Any]:
    """Verify all 21 files in `checkpoint8_snapshot/` against manifest and `batch8/` working copies."""
    snap8 = base / "checkpoint8_snapshot"
    work8 = stage_dir if stage_dir is not None else (base / "batch8")
    manifest_path = snap8 / "sha256.json"
    if not manifest_path.exists():
        raise ValueError(f"Missing Checkpoint 8 manifest: {manifest_path}")
    actual_manifest_sha = file_sha256(manifest_path)
    if actual_manifest_sha != SNAP8_MANIFEST_SHA256:
        raise ValueError(
            f"checkpoint8_snapshot/sha256.json digest mismatch: "
            f"{actual_manifest_sha} != {SNAP8_MANIFEST_SHA256}"
        )
    manifest: dict[str, str] = read(manifest_path)
    if len(manifest) != 21:
        raise ValueError(f"Expected 21 files in Checkpoint 8 manifest, got {len(manifest)}")

    for rel, expected_sha in sorted(manifest.items()):
        snap_file = snap8 / rel
        work_file = work8 / rel
        if not snap_file.exists():
            raise ValueError(f"Missing Checkpoint 8 snapshot file: {rel}")
        if not work_file.exists():
            raise ValueError(f"Missing Batch 8 working copy: {rel}")
        if file_sha256(snap_file) != expected_sha:
            raise ValueError(f"Checkpoint 8 snapshot digest mismatch for {rel}")
        if file_sha256(work_file) != expected_sha:
            raise ValueError(f"Batch 8 working copy differs from snapshot for {rel}")

    b8_stop = read(work8 / B8_STOP_FILE)
    if (
        b8_stop.get("stop_reason") != "duplicate_limit"
        or b8_stop.get("attempted") != 48
        or b8_stop.get("remaining") != 72
    ):
        raise ValueError(f"Batch 8 terminal stop altered: {b8_stop}")

    return {
        "manifest_sha256": actual_manifest_sha,
        "verified_files": len(manifest),
        "batch8_stop": b8_stop["stop_reason"],
        "batch8_attempted": b8_stop["attempted"],
        "batch8_remaining": b8_stop["remaining"],
    }


def validate_batch8_control_overlay(
    *,
    base: Path = BASE,
    stage_dir: Path | None = None,
    check_overlaps: bool = False,
) -> dict[str, Any]:
    """Fail-closed validation of Checkpoint 8 snapshot, prior layers, exact 75/49 replay, and survivor digests."""
    work8 = stage_dir if stage_dir is not None else (base / "batch8")
    snap8_info = verify_checkpoint8_snapshot(base=base, stage_dir=work8)
    ov7 = validate_batch7_stage1_decision_overlay(base=base)

    replayed_report, awaiting, next_group, combined_434_sft = inspect_batch8(
        base=base, stage_dir=work8, check_overlaps=check_overlaps, overlay=ov7
    )
    saved_report = read(work8 / B8_REPORT_FILE)
    if replayed_report != saved_report:
        raise ValueError("Replayed Batch 8 report differs from saved r4_batch8_report.json")
    if (
        replayed_report["attempted"] != 48
        or replayed_report["remaining"] != 72
        or replayed_report["next_dispatch"] != 0
        or replayed_report["stop_reason"] != "duplicate_limit"
        or replayed_report["tripped_stop"] != "duplicate_limit"
        or awaiting
        or next_group
    ):
        raise ValueError("Batch 8 terminal state / 72-root untouched invariant failed")
    if round(replayed_report["cumulative_usd"], 9) != BATCH8_FINAL_USD:
        raise ValueError(f"Unexpected Batch 8 cumulative USD: {replayed_report['cumulative_usd']}")

    b8_sft = _read_jsonl(work8 / B8_SFT_FILE)
    b8_rl = _read_jsonl(work8 / B8_RL_FILE)
    b8_reviews = _read_jsonl(work8 / B8_REVIEW_FILE)
    if len(b8_sft) != 17 or len(b8_rl) != 17 or len(b8_reviews) != 17:
        raise ValueError(
            f"Expected 17/17/17 Batch 8 SFT/RL/review rows, got {len(b8_sft)}/{len(b8_rl)}/{len(b8_reviews)}"
        )

    combined_sft = list(ov7["pairs"]["sft"]) + list(b8_sft)
    combined_rl = list(ov7["pairs"]["rl"]) + list(b8_rl)
    combined_repairs = list(ov7["pairs"]["repairs"])
    if len(combined_sft) != 434 or len(combined_rl) != 434 or len(combined_repairs) != 31:
        raise ValueError(
            f"Unexpected combined pair counts: {len(combined_sft)}/{len(combined_rl)}/{len(combined_repairs)}"
        )
    check_pairs(sft=combined_sft, rl=combined_rl, repairs=combined_repairs)
    if check_overlaps:
        _audit_overlaps(combined_sft)

    all_families = cluster_candidate_families(combined_sft, strict_lineage=True)
    by_member_fid = {m["id"]: fam["family_id"] for fam in all_families for m in fam["members"]}

    b8_blocked = [
        {"id": r["id"], "family_id": by_member_fid[r["id"]], "decision": r["decision"]}
        for r in b8_reviews
        if r["decision"] != "accept"
    ]
    all_conservative_flags = list(ov7["all_conservative_flags"]) + b8_blocked
    kept_cons, summary_cons = review_families(all_families, all_conservative_flags)

    if summary_cons != replayed_report["reviewed_inventory"]:
        raise ValueError(f"Reclustered Batch 8 summary mismatch: {summary_cons} != {replayed_report['reviewed_inventory']}")
    if (
        summary_cons["families"] != 212
        or summary_cons["rows"] != 236
        or summary_cons["excluded_families"] != 161
        or summary_cons["quarantined_families"] != 33
        or summary_cons["eligible"] != {"algo_unit": 75, "context_unit": 49}
    ):
        raise ValueError(f"Unexpected post-Batch-8 conservative summary: {summary_cons}")

    surv_algo_fams = sorted(
        fam["family_id"] for fam in kept_cons if fam["track"] == "algo_unit" and fam["eligible_for_holdout"]
    )
    surv_ctx_fams = sorted(
        fam["family_id"] for fam in kept_cons if fam["track"] == "context_unit" and fam["eligible_for_holdout"]
    )
    algo_hash = _id_list_sha256(surv_algo_fams)
    ctx_hash = _id_list_sha256(surv_ctx_fams)
    if algo_hash != SURVIVING_75_ALGO_FAMILIES_SHA256:
        raise ValueError(f"Surviving 75 algo families digest mismatch: {algo_hash}")
    if ctx_hash != SURVIVING_49_CTX_FAMILIES_SHA256:
        raise ValueError(f"Surviving 49 context families digest mismatch: {ctx_hash}")

    kept_fids = {fam["family_id"] for fam in kept_cons}
    blocked_fids = {fam["family_id"] for fam in all_families} - kept_fids
    filtered = filter_blocked_records(combined_sft, combined_rl, combined_repairs, blocked_fids)
    check_pairs(**filtered)
    if any(r["family_id"] in blocked_fids for k in ("sft", "rl", "repairs") for r in filtered[k]):
        raise ValueError("Blocked family leaked into filtered post-Batch-8 records")
    if len(filtered["sft"]) != 236 or len(filtered["rl"]) != 236 or len(filtered["repairs"]) != 31:
        raise ValueError(
            f"Unexpected filtered post-Batch-8 counts: "
            f"{len(filtered['sft'])}/{len(filtered['rl'])}/{len(filtered['repairs'])}"
        )

    return {
        "checkpoint8_snapshot": snap8_info,
        "checkpoint7_stage1_snapshot": ov7["checkpoint7_stage1_snapshot"],
        "checkpoint6_snapshot": ov7["checkpoint6_snapshot"],
        "frozen_rules": ov7["frozen_rules"],
        "conservative": summary_cons,
        "surviving_75_algo_families_sha256": algo_hash,
        "surviving_49_context_families_sha256": ctx_hash,
        "filtered_conservative_counts": {
            "sft": len(filtered["sft"]),
            "rl": len(filtered["rl"]),
            "repairs": len(filtered["repairs"]),
        },
        "all_conservative_flags": all_conservative_flags,
        "pairs": {"sft": combined_sft, "rl": combined_rl, "repairs": combined_repairs},
        "batch8_report": replayed_report,
        "batch8_ledger": read(work8 / B8_BUDGET_FILE),
    }


def _strip_marker(stdout: str) -> str:
    lines = [ln for ln in stdout.splitlines() if ln.strip() != UNIT_PASS_MARKER]
    return "\n".join(lines).strip()


def replay_batch8_controls(
    *,
    base: Path = BASE,
    stage_dir: Path | None = None,
) -> dict[str, Any]:
    """Replay all 6 accepted Batch 8 controls (original suite x2 + saved probe x2) via Docker with named args."""
    work8 = stage_dir if stage_dir is not None else (base / "batch8")
    b8_sft_by_id = {r["id"]: r for r in _read_jsonl(work8 / B8_SFT_FILE)}
    b8_rev_by_id = {r["id"]: r for r in _read_jsonl(work8 / B8_REVIEW_FILE)}

    accepted = sorted(rid for rid, rev in b8_rev_by_id.items() if rev.get("decision") == "accept")
    if tuple(accepted) != ACCEPTED_BATCH8_IDS:
        raise ValueError(f"Unexpected accepted Batch 8 IDs: {accepted}")

    results: dict[str, Any] = {}
    with CompilePool(workers=2, image=IMAGE) as pool:
        for rid in ACCEPTED_BATCH8_IDS:
            row = b8_sft_by_id[rid]
            rev = b8_rev_by_id[rid]
            solution = extract_code(row["assistant"])
            ctx_raw = row.get("context", "")
            ctx_str = "" if not ctx_raw or ctx_raw.strip().upper() == "NONE" else ctx_raw

            # 1. Original suite x2 (named arguments!)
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

            # 2. Saved boundary probe x2 (named arguments!)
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
                "family_id": row["family_id"],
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
        print(json.dumps(replay_batch8_controls(), indent=2))
        raise SystemExit(0)

    check_ov = "--check-overlaps" in sys.argv
    ov = validate_batch8_control_overlay(check_overlaps=check_ov)
    out: dict[str, Any] = {
        "checkpoint8_snapshot": ov["checkpoint8_snapshot"],
        "checkpoint7_stage1_snapshot": ov["checkpoint7_stage1_snapshot"],
        "conservative": ov["conservative"],
        "surviving_75_algo_families_sha256": ov["surviving_75_algo_families_sha256"],
        "surviving_49_context_families_sha256": ov["surviving_49_context_families_sha256"],
        "filtered_conservative_counts": ov["filtered_conservative_counts"],
    }
    if "--replay-controls" in sys.argv:
        out["controls_replay"] = replay_batch8_controls()
    print(json.dumps(out, indent=2))
