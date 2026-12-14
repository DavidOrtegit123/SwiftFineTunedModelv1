"""Fail-closed control verification and Stage 1 decision overlay for Round 4 §2 Batch 8.

Verifies:
- 23-file manifest in `data/synth/round4/checkpoint7_stage1_snapshot/` against both
  snapshot and `data/synth/round4/batch7_stage1/` working copies.
- All prior layers via `validate_hardening_decision_overlay()` (including 38-file
  Checkpoint 6 snapshot, frozen rules, Batch 5 paused, Batch 6 terminal).
- Stage 1 terminal stop (`verification_reserve`, 44/60 attempted, last 16 untouched,
  `next_dispatch=0`) and exact replay of `r4_batch7_report.json` (72/47).
- Pinned Astra Stage 1 decision (`results/round4_s2_batch7_decision.json`, SHA-256
  `1e0beeb87b11744a6de0c63544a38e41daf103554f6b0cef4f34c9f488a59aed`).
- Full-corpus reclustering (417 SFT rows) before applying prior blocks + Stage 1 reviews +
  `r4_q2_001453` exclusion -> exact 72/46 conservative counts and surviving 46 context
  family IDs digest (`71653912c41835e3ce70b932aa263f541d091a6a3dd78bba783ad2439ccf6753`).
- Optional 2x isolated Docker Swift 5 `-Onone` replay of both witnesses (`001453` and `001452`).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from data_gen.dedup import file_sha256
from data_gen.round3_deepseek_synth import FLAGS_SWIFT5
from data_gen.round4_batch5 import IMAGE, fingerprint, read
from data_gen.round4_batch6 import BASE, STOP_FILE as BATCH6_STOP_FILE
from data_gen.round4_batch7 import (
    BUDGET_FILE as B7_BUDGET_FILE,
    REPORT_FILE as B7_REPORT_FILE,
    REVIEW_FILE as B7_REVIEW_FILE,
    RL_FILE as B7_RL_FILE,
    SFT_FILE as B7_SFT_FILE,
    STAGE_DIR as B7_STAGE_DIR,
    STOP_FILE as B7_STOP_FILE,
    inspect as inspect_batch7,
)
from data_gen.round4_checkpoint6_review import filter_blocked_records
from data_gen.round4_context_audit import _id_list_sha256
from data_gen.round4_hardening import (
    HARDENING_DECISION_FILE_SHA256,
    validate_hardening_decision_overlay,
)
from data_gen.round4_lineage import _read_jsonl
from data_gen.round4_quality import check_pairs, review_families
from data_gen.round4_split import cluster_candidate_families
from eval.benchmarks import extract_code
from eval.sandbox import CompilePool, cleanup_job, run_binary
from scripts.colab_phase1_data import UNIT_PASS_MARKER, assemble_unit_test_swift

REPO = Path(__file__).resolve().parents[1]
BATCH7_DECISION_FILE = REPO / "results/round4_s2_batch7_decision.json"
SNAP7_DIR = BASE / "checkpoint7_stage1_snapshot"

BATCH7_DECISION_SHA256 = "1e0beeb87b11744a6de0c63544a38e41daf103554f6b0cef4f34c9f488a59aed"
SNAP7_MANIFEST_SHA256 = "ef0f6f663e52bf06ff470a9cc13cbfb0f40acdabd2f05c79670fcf4f15efcb1e"
STAGE1_REVIEW_SHA256 = "db37e59ef6f85ccc11dadfad6bd86ed91c9798073610a616c917ab1b633461de"
STAGE1_SFT_SHA256 = "2b6dad23fa9acad94292084d23bc2480c0c7f3a20497778d61e4f4c06e793681"
SURVIVING_46_CTX_FAMILIES_SHA256 = "71653912c41835e3ce70b932aa263f541d091a6a3dd78bba783ad2439ccf6753"

STAGE1_FINAL_USD = 2.053139612
BATCH5_REPORT_FILE = "r4_batch5_report.json"


def verify_checkpoint7_stage1_snapshot(
    base: Path = BASE,
    stage_dir: Path | None = None,
) -> dict[str, Any]:
    """Verify all 23 files in `checkpoint7_stage1_snapshot/` against manifest and working copies."""
    snap7 = base / "checkpoint7_stage1_snapshot"
    work7 = stage_dir if stage_dir is not None else (base / "batch7_stage1")
    manifest_path = snap7 / "sha256.json"
    if not manifest_path.exists():
        raise ValueError(f"Missing Checkpoint 7 Stage 1 manifest: {manifest_path}")
    actual_manifest_sha = file_sha256(manifest_path)
    if actual_manifest_sha != SNAP7_MANIFEST_SHA256:
        raise ValueError(
            f"checkpoint7_stage1_snapshot/sha256.json digest mismatch: "
            f"{actual_manifest_sha} != {SNAP7_MANIFEST_SHA256}"
        )
    manifest: dict[str, str] = read(manifest_path)
    if len(manifest) != 23:
        raise ValueError(f"Expected 23 files in Stage 1 manifest, got {len(manifest)}")

    for rel, expected_sha in sorted(manifest.items()):
        snap_file = snap7 / rel
        work_file = work7 / rel
        if not snap_file.exists():
            raise ValueError(f"Missing Stage 1 snapshot file: {rel}")
        if not work_file.exists():
            raise ValueError(f"Missing Stage 1 working copy: {rel}")
        if file_sha256(snap_file) != expected_sha:
            raise ValueError(f"Stage 1 snapshot digest mismatch for {rel}")
        if file_sha256(work_file) != expected_sha:
            raise ValueError(f"Stage 1 working copy differs from snapshot for {rel}")

    if manifest.get(B7_REVIEW_FILE) != STAGE1_REVIEW_SHA256:
        raise ValueError("Stage 1 review queue digest mismatch in manifest")
    if manifest.get(B7_SFT_FILE) != STAGE1_SFT_SHA256:
        raise ValueError("Stage 1 SFT file digest mismatch in manifest")

    # Verify prior stops preserved: Batch 5 paused, Batch 6 terminal, Stage 1 terminal
    b5_report_path = base / BATCH5_REPORT_FILE
    if not b5_report_path.exists():
        raise ValueError("Batch 5 report missing")
    b5_report = read(b5_report_path)
    if b5_report.get("stop_reason") != "duplicate_limit" or b5_report.get("next_wave") != 0:
        raise ValueError(f"Batch 5 paused stop (duplicate_limit, next_wave=0) altered: {b5_report}")
    b6_stop = base / BATCH6_STOP_FILE
    if not b6_stop.exists() or read(b6_stop).get("stop_reason") != "track_targets_met":
        raise ValueError("Batch 6 terminal stop (track_targets_met) missing or altered")
    b7_stop = work7 / B7_STOP_FILE
    b7_stop_data = read(b7_stop)
    if (
        b7_stop_data.get("stop_reason") != "verification_reserve"
        or b7_stop_data.get("attempted") != 44
        or b7_stop_data.get("remaining") != 16
    ):
        raise ValueError(f"Stage 1 terminal stop altered: {b7_stop_data}")

    return {
        "manifest_sha256": actual_manifest_sha,
        "verified_files": len(manifest),
        "stage1_stop": b7_stop_data["stop_reason"],
        "stage1_attempted": b7_stop_data["attempted"],
        "stage1_remaining": b7_stop_data["remaining"],
    }


def validate_batch7_stage1_decision_overlay(
    *,
    base: Path = BASE,
    stage_dir: Path | None = None,
    decision_path: Path = BATCH7_DECISION_FILE,
) -> dict[str, Any]:
    """Fail-closed validation of Stage 1 snapshot, historical 72/47 replay, and Astra's 72/46 decision."""
    work7 = stage_dir if stage_dir is not None else (base / "batch7_stage1")
    snap7_info = verify_checkpoint7_stage1_snapshot(base=base, stage_dir=work7)
    ov = validate_hardening_decision_overlay(base=base)

    # Replay historical Stage 1 report read-only and verify exact match (72/47, next_dispatch=0)
    replayed_report, awaiting, next_group, combined_417_sft = inspect_batch7(
        base=base, stage_dir=work7, overlay=ov
    )
    saved_report = read(work7 / B7_REPORT_FILE)
    if replayed_report != saved_report:
        raise ValueError("Replayed Stage 1 report differs from saved r4_batch7_report.json")
    if (
        replayed_report["attempted"] != 44
        or replayed_report["remaining"] != 16
        or replayed_report["next_dispatch"] != 0
        or replayed_report["stop_reason"] != "verification_reserve"
        or replayed_report["tripped_stop"] != "verification_reserve"
        or awaiting
        or next_group
    ):
        raise ValueError("Stage 1 terminal state / 16-root untouched invariant failed")
    hist_inv = replayed_report["reviewed_inventory"]
    if hist_inv["eligible"] != {"algo_unit": 72, "context_unit": 47}:
        raise ValueError(f"Unexpected historical Stage 1 eligible counts: {hist_inv['eligible']}")
    if round(replayed_report["cumulative_usd"], 9) != STAGE1_FINAL_USD:
        raise ValueError(f"Unexpected Stage 1 cumulative USD: {replayed_report['cumulative_usd']}")

    # Pin Astra Stage 1 decision JSON
    if not decision_path.exists():
        raise ValueError(f"Missing Batch 7 Stage 1 decision file: {decision_path}")
    actual_dec_sha = file_sha256(decision_path)
    if actual_dec_sha != BATCH7_DECISION_SHA256:
        raise ValueError(
            f"round4_s2_batch7_decision.json digest mismatch: "
            f"{actual_dec_sha} != {BATCH7_DECISION_SHA256}"
        )
    decision = read(decision_path)
    if (
        decision.get("checkpoint7_stage1_manifest_sha256") != SNAP7_MANIFEST_SHA256
        or decision.get("hardening_decision_sha256") != HARDENING_DECISION_FILE_SHA256
        or decision.get("stage1_review_sha256") != STAGE1_REVIEW_SHA256
        or decision.get("stage1_sft_sha256") != STAGE1_SFT_SHA256
        or decision.get("docker_image") != IMAGE
        or list(decision.get("swift_flags") or []) != list(FLAGS_SWIFT5)
    ):
        raise ValueError("Batch 7 decision JSON internal reference hash/config mismatch")

    b7_sft = _read_jsonl(work7 / B7_SFT_FILE)
    b7_rl = _read_jsonl(work7 / B7_RL_FILE)
    b7_reviews = _read_jsonl(work7 / B7_REVIEW_FILE)
    if len(b7_sft) != 14 or len(b7_rl) != 14 or len(b7_reviews) != 14:
        raise ValueError(
            f"Expected 14/14/14 Stage 1 SFT/RL/review rows, got {len(b7_sft)}/{len(b7_rl)}/{len(b7_reviews)}"
        )

    b7_sft_by_id = {r["id"]: r for r in b7_sft}
    b7_rev_by_id = {r["id"]: r for r in b7_reviews}

    # Validate exact changes (only r4_q2_001453 accept -> exclude) and controls (r4_q2_001452 accept -> accept)
    changes = decision.get("changes", [])
    controls = decision.get("controls", [])
    if len(changes) != 1 or changes[0].get("id") != "r4_q2_001453":
        raise ValueError(f"Expected single change for r4_q2_001453, got {changes}")
    if len(controls) != 1 or controls[0].get("id") != "r4_q2_001452":
        raise ValueError(f"Expected single control for r4_q2_001452, got {controls}")

    ch = changes[0]
    row_1453 = b7_sft_by_id["r4_q2_001453"]
    if (
        ch.get("family_id") != row_1453["family_id"]
        or ch.get("source_sha256") != fingerprint(row_1453)
        or ch.get("prior") != "accept"
        or b7_rev_by_id["r4_q2_001453"]["decision"] != "accept"
        or ch.get("decision") != "exclude"
    ):
        raise ValueError("Change validation failed for r4_q2_001453")

    ctrl = controls[0]
    row_1452 = b7_sft_by_id["r4_q2_001452"]
    if (
        ctrl.get("family_id") != row_1452["family_id"]
        or ctrl.get("source_sha256") != fingerprint(row_1452)
        or ctrl.get("prior") != "accept"
        or b7_rev_by_id["r4_q2_001452"]["decision"] != "accept"
        or ctrl.get("decision") != "accept"
    ):
        raise ValueError("Control validation failed for r4_q2_001452")

    # Recluster FULL 417-row inventory BEFORE applying prior blocks + Stage 1 reviews + 001453 exclusion
    combined_sft = list(ov["pairs"]["sft"]) + list(b7_sft)
    combined_rl = list(ov["pairs"]["rl"]) + list(b7_rl)
    combined_repairs = list(ov["pairs"]["repairs"])
    if len(combined_sft) != 417 or len(combined_rl) != 417 or len(combined_repairs) != 31:
        raise ValueError(
            f"Unexpected combined pair counts: {len(combined_sft)}/{len(combined_rl)}/{len(combined_repairs)}"
        )
    check_pairs(sft=combined_sft, rl=combined_rl, repairs=combined_repairs)

    all_families = cluster_candidate_families(combined_sft, strict_lineage=True)
    by_member_fid = {m["id"]: fam["family_id"] for fam in all_families for m in fam["members"]}
    if by_member_fid["r4_q2_001453"] != ch["family_id"] or by_member_fid["r4_q2_001452"] != ctrl["family_id"]:
        raise ValueError("Reclustered family ID mismatch for 001453 or 001452")

    # Stage 1 historical blocked flags (4 blocked rows in Stage 1 review)
    stage1_hist_blocked = [
        {"id": r["id"], "family_id": by_member_fid[r["id"]], "decision": r["decision"]}
        for r in b7_reviews
        if r["decision"] != "accept"
    ]
    _, summary_hist = review_families(all_families, list(ov["all_conservative_flags"]) + stage1_hist_blocked)
    if summary_hist != hist_inv:
        raise ValueError(f"Reclustered historical Stage 1 summary mismatch: {summary_hist} vs {hist_inv}")

    # Apply single new exclusion (r4_q2_001453)
    stage1_final_flags = stage1_hist_blocked + [
        {"id": "r4_q2_001453", "family_id": by_member_fid["r4_q2_001453"], "decision": "exclude"}
    ]
    all_conservative_flags = list(ov["all_conservative_flags"]) + stage1_final_flags
    kept_cons, summary_cons = review_families(all_families, all_conservative_flags)

    if summary_cons != decision["conservative"]:
        raise ValueError(
            f"After-review conservative recount mismatch: {summary_cons} != {decision['conservative']}"
        )

    surv_ctx_fams = sorted(
        fam["family_id"]
        for fam in kept_cons
        if fam["track"] == "context_unit" and fam["eligible_for_holdout"]
    )
    surv_ctx_hash = _id_list_sha256(surv_ctx_fams)
    if (
        len(surv_ctx_fams) != 46
        or surv_ctx_hash != SURVIVING_46_CTX_FAMILIES_SHA256
        or decision.get("surviving_context_families_sha256") != SURVIVING_46_CTX_FAMILIES_SHA256
    ):
        raise ValueError(
            f"Surviving 46 context family IDs digest mismatch: {surv_ctx_hash} "
            f"(count={len(surv_ctx_fams)})"
        )

    kept_fids = {fam["family_id"] for fam in kept_cons}
    blocked_fids = {fam["family_id"] for fam in all_families} - kept_fids
    filtered = filter_blocked_records(combined_sft, combined_rl, combined_repairs, blocked_fids)
    check_pairs(**filtered)
    if any(r["family_id"] in blocked_fids for k in ("sft", "rl", "repairs") for r in filtered[k]):
        raise ValueError("Blocked family leaked into filtered conservative records")
    if len(filtered["sft"]) != 230 or len(filtered["rl"]) != 230 or len(filtered["repairs"]) != 31:
        raise ValueError(
            f"Unexpected filtered conservative counts: "
            f"{len(filtered['sft'])}/{len(filtered['rl'])}/{len(filtered['repairs'])}"
        )

    return {
        "batch7_decision_sha256": actual_dec_sha,
        "checkpoint7_stage1_snapshot": snap7_info,
        "historical_stage1": summary_hist,
        "conservative": summary_cons,
        "surviving_46_context_families_sha256": surv_ctx_hash,
        "filtered_conservative_counts": {
            "sft": len(filtered["sft"]),
            "rl": len(filtered["rl"]),
            "repairs": len(filtered["repairs"]),
        },
        "all_conservative_flags": all_conservative_flags,
        "pairs": {"sft": combined_sft, "rl": combined_rl, "repairs": combined_repairs},
        "stage1_report": replayed_report,
        "stage1_ledger": read(work7 / B7_BUDGET_FILE),
        "checkpoint6_snapshot": ov["checkpoint6_snapshot"],
        "frozen_rules": ov["frozen_rules"],
    }


def _strip_marker(stdout: str) -> str:
    """Strip the harness UNIT_PASS_MARKER line from stdout while preserving all program output."""
    lines = [ln for ln in stdout.splitlines() if ln.strip() != UNIT_PASS_MARKER]
    return "\n".join(lines).strip()


def replay_batch7_witnesses(
    *,
    base: Path = BASE,
    stage_dir: Path | None = None,
    decision_path: Path = BATCH7_DECISION_FILE,
) -> dict[str, Any]:
    """Replay both Stage 1 witnesses (001453 excluded, 001452 control) twice each in isolated Docker."""
    work7 = stage_dir if stage_dir is not None else (base / "batch7_stage1")
    decision = read(decision_path)
    b7_sft_by_id = {r["id"]: r for r in _read_jsonl(work7 / B7_SFT_FILE)}

    results: dict[str, Any] = {}
    with CompilePool(workers=2, image=IMAGE) as pool:
        for group_name in ("changes", "controls"):
            for entry in decision[group_name]:
                rid = entry["id"]
                row = b7_sft_by_id[rid]
                solution = extract_code(row["assistant"])

                # 1. Original suite x2
                orig_src = assemble_unit_test_swift(
                    solution=solution, tests=row["tests"], context=row["context"]
                )
                orig_comp = pool.compile(orig_src, flags=FLAGS_SWIFT5)
                if not orig_comp.ok:
                    cleanup_job(orig_comp.job_dir)
                    raise RuntimeError(f"Original suite failed to compile for {rid}: {orig_comp.stderr[:400]}")
                orig_codes: list[int] = []
                try:
                    for _ in range(2):
                        rr = run_binary(orig_comp.job_dir, image=IMAGE, run_timeout_s=5)
                        orig_codes.append(rr.exit_code)
                        if rr.status != "ok" or UNIT_PASS_MARKER not in rr.stdout:
                            raise RuntimeError(f"Original suite failed for {rid}: {rr.status} {rr.stderr[:200]}")
                finally:
                    cleanup_job(orig_comp.job_dir)

                # 2. Witness probe x2 (compare stdout without harness marker even when exit_code == 0)
                probe_src = assemble_unit_test_swift(
                    solution=solution, tests=entry["probe_tests"], context=row["context"]
                )
                probe_comp = pool.compile(probe_src, flags=FLAGS_SWIFT5)
                if not probe_comp.ok:
                    cleanup_job(probe_comp.job_dir)
                    raise RuntimeError(f"Witness probe failed to compile for {rid}: {probe_comp.stderr[:400]}")
                probe_codes: list[int] = []
                probe_stdouts: list[str] = []
                try:
                    for _ in range(2):
                        rr = run_binary(probe_comp.job_dir, image=IMAGE, run_timeout_s=5)
                        probe_codes.append(rr.exit_code)
                        probe_stdouts.append(_strip_marker(rr.stdout))
                finally:
                    cleanup_job(probe_comp.job_dir)

                if orig_codes != entry["original_exit_codes"]:
                    raise RuntimeError(f"Original exit codes mismatch for {rid}: {orig_codes}")
                if probe_codes != entry["probe_exit_codes"]:
                    raise RuntimeError(f"Probe exit codes mismatch for {rid}: {probe_codes}")
                if probe_stdouts != entry["observed_stdout"]:
                    raise RuntimeError(
                        f"Probe stdout mismatch for {rid}: {probe_stdouts!r} != {entry['observed_stdout']!r}"
                    )

                results[rid] = {
                    "decision": entry["decision"],
                    "original_exit_codes": orig_codes,
                    "probe_exit_codes": probe_codes,
                    "expected_stdout": entry["expected_stdout"],
                    "observed_stdout": probe_stdouts,
                    "matches_expected_stdout": all(s == entry["expected_stdout"] for s in probe_stdouts),
                }
    return results


if __name__ == "__main__":
    import sys

    if "--witnesses-only" in sys.argv:
        print(json.dumps(replay_batch7_witnesses(), indent=2))
        raise SystemExit(0)

    ov = validate_batch7_stage1_decision_overlay()
    out: dict[str, Any] = {
        "batch7_decision_sha256": ov["batch7_decision_sha256"],
        "checkpoint7_stage1_snapshot": ov["checkpoint7_stage1_snapshot"],
        "historical_stage1": ov["historical_stage1"],
        "conservative": ov["conservative"],
        "surviving_46_context_families_sha256": ov["surviving_46_context_families_sha256"],
        "filtered_conservative_counts": ov["filtered_conservative_counts"],
    }
    if "--replay-witnesses" in sys.argv:
        out["witness_replay"] = replay_batch7_witnesses()
    print(json.dumps(out, indent=2))
