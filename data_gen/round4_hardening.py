"""Offline verifier, replay harness, and Docker diagnostic runner for Round 4 §2 hardening.

Strictly $0 offline: never calls any external API, never modifies historical snapshots,
queues, flags, ledger, stop records, or frozen split/eval rules, and never materializes
a training or split dataset. All Swift compilation/execution runs exclusively inside the
disposable `--network none --read-only` Docker sandbox via `eval/sandbox.py`.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any

from data_gen.dedup import file_sha256
from data_gen.round3_deepseek_synth import FLAGS_SWIFT5
from data_gen.round4_batch5 import fingerprint, prior_flags, read
from data_gen.round4_batch6 import BASE, REVIEW as BATCH6_REVIEW, inspect as inspect_batch6
from data_gen.round4_batch6_prep import _batch5_blocked_flags, validate_audit_decisions, verify_frozen_rules
from data_gen.round4_checkpoint6_review import (
    filter_blocked_records,
    validate_batch23_dispositions,
    validate_checkpoint6_decisions,
    verify_batch23_queues,
    verify_checkpoint6_snapshot,
)
from data_gen.round4_context_audit import (
    CONTEXT_AUDIT_MANIFEST_SHA256,
    CONTEXT_CONTROLS,
    INFRA_ERROR_STATUSES,
    NUMERIC_DECISION_FILE,
    NUMERIC_DECISION_FILE_SHA256,
    _id_list_sha256,
    _validate_run_pair,
    extract_target_106_context,
    validate_context_audit,
    validate_context_manifest,
    validate_numeric_final_decision,
)
from data_gen.round4_lineage import _read_jsonl, _write_jsonl, reconcile_continuation, verify_checkpoint2
from data_gen.round4_numeric_audit import (
    DECISION_FILE as BATCH23_DECISION_FILE,
    extract_target_95,
    validate_batch23_final_decision,
    validate_numeric_audit,
)
from data_gen.round4_quality import check_pairs, review_families
from data_gen.round4_quality_gate import check_sft_record, strip_fences
from data_gen.round4_split import cluster_candidate_families
from eval.sandbox import CompilePool, DEFAULT_IMAGE, cleanup_job, run_binary
from scripts.colab_phase1_data import UNIT_PASS_MARKER, assemble_unit_test_swift

REPO = Path(__file__).resolve().parents[1]
CONTEXT_DECISION_FILE = REPO / "results/round4_s2_context_decision.json"
HARDENING_DECISION_FILE = REPO / "results/round4_s2_hardening_decision.json"
HARDENING_DIR = BASE / "checkpoint6_hardening"

CONTEXT_AUDIT_DECISIONS_SHA256 = "15d636620e4143dcd9bd91673129fd95d51548b2941635e3f7113e7eab0a4ce3"
CONTEXT_DECISION_FILE_SHA256 = "818f46e58a1a94b3d240423c1b568a5d96e16216e4f97a9f9a7877578699c45c"
HARDENING_DECISION_FILE_SHA256 = "f5183d5fb1f12647e466ef9ce2033db3b59111a96c958ebe662a58492dcf6a46"
HARDENING_MANIFEST_SHA256 = "eed28da401903998e2db08d78d334ac7acdc1916b80e19552fb09fad32447c9b"
HARDENING_PROBE_EVIDENCE_SHA256 = "ba5ea307b0c1c2ca6179d8e3e7cac5cbd02918f1401fbdfda804e78bd35e5f2d"
SURVIVING_37_CTX_MEMBERS_SHA256 = "7c5a3ff8cebc09b6ac1d52810cbecd8d3fb51da6957747a4eeb11cceec4e0fa2"
SURVIVING_37_CTX_FAMILIES_SHA256 = "0cd2f54e0b549d0bd07028be88aae0af2911f2239ac51e6cfeb4e341dcfb939d"

SURVIVING_38_CTX_MEMBERS_SHA256 = "623c85b1fb1e890ce255a7de566839c0051741b57e28095027041e053ef42237"
SURVIVING_38_CTX_FAMILIES_SHA256 = "62ffe2d9ebc69c0f5b17f12d0019022e50ea656ccb711c03713be2a9068d3235"

EXPECTED_CTX_OVERRIDES = (
    "r4_b1_0024",
    "r4_q2_000067",
    "r4_q2_000127",
    "r4_q2_000549",
    "r4_q2_000816",
)
EXPECTED_CTX_ADDITIONS = (
    "r4_b2_0121",
    "r4_q2_000227",
    "r4_q2_000289",
    "r4_q2_000474",
    "r4_q2_000922",
    "r4_q2_000984",
    "r4_q2_000985",
    "r4_q2_000990",
    "r4_q2_001094",
)
ORIGINAL_10_HIDDEN_INTERFACES = (
    "r4_q2_000232",
    "r4_q2_000287",
    "r4_q2_000557",
    "r4_q2_000641",
    "r4_q2_000773",
    "r4_q2_000842",
    "r4_q2_000859",
    "r4_q2_000896",
    "r4_q2_000977",
    "r4_q2_001039",
)
REQUIRED_HARDENING_FILES = frozenset({
    "replay_106_context.jsonl",
    "replay_95_numeric.jsonl",
    "probe_evidence.json",
    "hardening_summary.json",
})


def validate_context_final_decision(
    target_106_members: list[dict[str, Any]],
    screen_106_rows: list[dict[str, Any]],
    orig_context_decisions: list[dict[str, Any]],
    decision_path: Path = CONTEXT_DECISION_FILE,
    base: Path = BASE,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Fail-closed validation of Astra's final 67-member context decision JSON (54 exclude / 13 quarantine)."""
    ctx_dir = base / "checkpoint6_context_audit"
    if file_sha256(ctx_dir / "sha256.json") != CONTEXT_AUDIT_MANIFEST_SHA256:
        raise ValueError("checkpoint6_context_audit/sha256.json digest mismatch")
    if file_sha256(ctx_dir / "context_audit_decisions.jsonl") != CONTEXT_AUDIT_DECISIONS_SHA256:
        raise ValueError("context_audit_decisions.jsonl digest mismatch")
    if file_sha256(decision_path) != CONTEXT_DECISION_FILE_SHA256:
        raise ValueError("round4_s2_context_decision.json digest mismatch")

    dec_data = read(decision_path)
    if dec_data.get("context_audit_manifest_sha256") != CONTEXT_AUDIT_MANIFEST_SHA256:
        raise ValueError("Final context decision context_audit_manifest_sha256 mismatch")
    if dec_data.get("context_audit_decisions_sha256") != CONTEXT_AUDIT_DECISIONS_SHA256:
        raise ValueError("Final context decision context_audit_decisions_sha256 mismatch")
    if dec_data.get("numeric_decision_sha256") != NUMERIC_DECISION_FILE_SHA256:
        raise ValueError("Final context decision numeric_decision_sha256 mismatch")

    by_id = {m["id"]: m for m in target_106_members}
    screen_by_id = {r["id"]: r for r in screen_106_rows}
    orig_by_id = {r["id"]: r for r in orig_context_decisions}
    if len(by_id) != 106 or len(screen_by_id) != 106:
        raise ValueError(f"Expected 106 target/screen members, got {len(by_id)}/{len(screen_by_id)}")
    if len(orig_by_id) != 58:
        raise ValueError(f"Expected 58 original context audit decisions, got {len(orig_by_id)}")

    # Validate 5 overrides against original flagged decisions, screen status, and source fingerprint
    overrides = dec_data.get("overrides", [])
    if len(overrides) != 5:
        raise ValueError(f"Expected 5 context overrides, got {len(overrides)}")
    ov_by_id: dict[str, dict[str, Any]] = {}
    for ov in overrides:
        rid = ov.get("id")
        if not rid or rid not in EXPECTED_CTX_OVERRIDES or rid in ov_by_id:
            raise ValueError(f"Unexpected or duplicate context override ID: {rid!r}")
        if rid not in orig_by_id or screen_by_id[rid]["screen_status"] != "flagged":
            raise ValueError(f"Override {rid} is not in original flagged audit set")
        row = by_id[rid]
        if (
            ov.get("family_id") != row["family_id"]
            or ov.get("source_sha256") != fingerprint(row)
            or ov.get("proposed") != orig_by_id[rid]["decision"]
            or ov.get("decision") not in ("exclude", "quarantine")
            or ov.get("decision") == ov.get("proposed")
        ):
            raise ValueError(f"Context override validation failed for {rid}")
        ov_by_id[rid] = ov
    if tuple(sorted(ov_by_id)) != EXPECTED_CTX_OVERRIDES:
        raise ValueError("Context override ID set mismatch")

    # Validate 9 additions against screen status (control / screened_out) and source fingerprint
    additions = dec_data.get("additions", [])
    if len(additions) != 9:
        raise ValueError(f"Expected 9 context additions, got {len(additions)}")
    add_by_id: dict[str, dict[str, Any]] = {}
    for add in additions:
        rid = add.get("id")
        if not rid or rid not in EXPECTED_CTX_ADDITIONS or rid in add_by_id:
            raise ValueError(f"Unexpected or duplicate context addition ID: {rid!r}")
        if rid in orig_by_id or rid in ov_by_id:
            raise ValueError(f"Addition {rid} conflicts with original flagged/override set")
        row = by_id[rid]
        screen_st = screen_by_id[rid]["screen_status"]
        if (
            add.get("family_id") != row["family_id"]
            or add.get("source_sha256") != fingerprint(row)
            or add.get("proposed") != screen_st
            or screen_st not in ("control", "screened_out")
            or add.get("decision") not in ("exclude", "quarantine")
        ):
            raise ValueError(f"Context addition validation failed for {rid}")
        add_by_id[rid] = add
    if tuple(sorted(add_by_id)) != EXPECTED_CTX_ADDITIONS:
        raise ValueError("Context addition ID set mismatch")

    # Validate final decision lists
    decs = dec_data.get("decisions", {})
    raw_excl = decs.get("exclude", [])
    raw_quar = decs.get("quarantine", [])
    if len(raw_excl) != len(set(raw_excl)) or len(raw_quar) != len(set(raw_quar)):
        raise ValueError("Duplicate IDs in final context decision lists")
    excl = set(raw_excl)
    quar = set(raw_quar)
    if excl & quar:
        raise ValueError(f"Conflicting IDs in both exclude and quarantine: {sorted(excl & quar)}")
    expected_ids = set(orig_by_id) | set(add_by_id)
    if (excl | quar) != expected_ids:
        raise ValueError("Final context decision IDs do not match 58 original + 9 additions")
    if len(excl) != 54 or len(quar) != 13:
        raise ValueError(f"Expected 54/13 final context decisions, got {len(excl)}/{len(quar)}")

    for rid in sorted(expected_ids):
        if rid in ov_by_id:
            expected_dec = ov_by_id[rid]["decision"]
        elif rid in add_by_id:
            expected_dec = add_by_id[rid]["decision"]
        else:
            expected_dec = orig_by_id[rid]["decision"]
        actual_dec = "exclude" if rid in excl else "quarantine"
        if actual_dec != expected_dec:
            raise ValueError(f"Unexplained final context decision mismatch for {rid}: {actual_dec} vs {expected_dec}")

    # Verify control distinction: 000474 excluded, 000871 not blocked
    if "r4_q2_000474" not in excl or "r4_q2_000871" in (excl | quar):
        raise ValueError("Control distinction violated: 000474 must be excluded and 000871 kept eligible")

    final_flags = [
        {"id": rid, "family_id": by_id[rid]["family_id"], "decision": "exclude"}
        for rid in sorted(excl)
    ] + [
        {"id": rid, "family_id": by_id[rid]["family_id"], "decision": "quarantine"}
        for rid in sorted(quar)
    ]
    distinct_fams = {f["family_id"] for f in final_flags}
    if len(distinct_fams) != 66:
        raise ValueError(f"Expected 66 distinct blocked context families, got {len(distinct_fams)}")

    return final_flags, {
        "overrides": len(ov_by_id),
        "additions": len(add_by_id),
        "exclude_members": len(excl),
        "quarantine_members": len(quar),
        "total_flagged_members": len(final_flags),
        "distinct_blocked_families": len(distinct_fams),
    }


def apply_final_context_decision(
    sft_rows: list[dict[str, Any]],
    rl_rows: list[dict[str, Any]],
    repair_rows: list[dict[str, Any]],
    prior_and_b23_flags: list[dict[str, Any]],
    numeric_final_flags: list[dict[str, str]],
    context_final_flags: list[dict[str, str]],
    retained_training_only: list[dict[str, Any]],
    context_probe_evidence: dict[str, Any],
) -> dict[str, Any]:
    """Verify both final recounts, permutation invariance, control distinction, and training supply."""
    # Verify historical index probe on 000474 is preserved as passing evidence
    p474 = context_probe_evidence.get("probes", {}).get("r4_q2_000474")
    if not p474:
        raise ValueError("Missing historical probe evidence for r4_q2_000474")
    _validate_run_pair(p474.get("probe_runs"), "historical_000474_probe", "r4_q2_000474", require_ok=True)

    families = cluster_candidate_families(sft_rows, strict_lineage=True)
    base_before_ctx = prior_and_b23_flags + numeric_final_flags
    ctx_excl_only = [f for f in context_final_flags if f["decision"] == "exclude"]

    kept_excl, s_excl = review_families(families, base_before_ctx + ctx_excl_only)
    kept_cons, s_cons = review_families(families, base_before_ctx + context_final_flags)

    # Verify exact expected final counts
    if (s_excl["families"], s_excl["rows"], s_excl["eligible"]["algo_unit"], s_excl["eligible"]["context_unit"]) != (
        210, 235, 72, 50
    ):
        raise ValueError(f"Final exclusions-only recount mismatch: {s_excl}")
    if (
        s_cons["families"],
        s_cons["rows"],
        s_cons["excluded_families"],
        s_cons["quarantined_families"],
        s_cons["eligible"]["algo_unit"],
        s_cons["eligible"]["context_unit"],
    ) != (198, 222, 146, 31, 72, 38):
        raise ValueError(f"Final conservative recount mismatch: {s_cons}")
    if s_excl["track_minimum_met"] or s_cons["track_minimum_met"]:
        raise ValueError("track_minimum_met must be False when either track eligible < 100")

    # Verify control distinction and no promotion of training-only retains
    for kept_view in (kept_excl, kept_cons):
        kept_by_id = {m["id"]: fam for fam in kept_view for m in fam["members"]}
        if "r4_q2_000474" in kept_by_id:
            raise ValueError("r4_q2_000474 must be excluded from surviving pool")
        fam_871 = kept_by_id.get("r4_q2_000871")
        if fam_871 is None or not fam_871["eligible_for_holdout"]:
            raise ValueError("Control r4_q2_000871 must remain eligible for holdout")
        for ret in retained_training_only:
            fam = kept_by_id.get(ret["id"])
            if fam is None or fam["eligible_for_holdout"]:
                raise ValueError(f"Retained training-only case {ret['id']} missing or promoted")

    # Verify exact 38 surviving context member and family hashes
    surv_ctx_fams = [f for f in kept_cons if f["track"] == "context_unit" and f["eligible_for_holdout"]]
    surv_ctx_members = [m for f in surv_ctx_fams for m in f["members"]]
    m_sha = _id_list_sha256([m["id"] for m in surv_ctx_members])
    f_sha = _id_list_sha256([f["family_id"] for f in surv_ctx_fams])
    if len(surv_ctx_members) != 38 or m_sha != SURVIVING_38_CTX_MEMBERS_SHA256:
        raise ValueError(f"Surviving 38 context members mismatch: n={len(surv_ctx_members)} sha={m_sha}")
    if len(surv_ctx_fams) != 38 or f_sha != SURVIVING_38_CTX_FAMILIES_SHA256:
        raise ValueError(f"Surviving 38 context families mismatch: n={len(surv_ctx_fams)} sha={f_sha}")

    # Verify permutation invariance on reversed SFT order
    rev_families = cluster_candidate_families(list(reversed(sft_rows)), strict_lineage=True)
    rev_kept_cons, rev_s_cons = review_families(rev_families, base_before_ctx + context_final_flags)
    if rev_s_cons != s_cons:
        raise ValueError(f"Permutation invariance violated: {rev_s_cons} vs {s_cons}")
    rev_surv_ctx_m = [
        m["id"] for f in rev_kept_cons if f["track"] == "context_unit" and f["eligible_for_holdout"] for m in f["members"]
    ]
    if _id_list_sha256(rev_surv_ctx_m) != SURVIVING_38_CTX_MEMBERS_SHA256:
        raise ValueError("Permutation invariance violated on surviving 38 context member hash")

    # Verify whole-family filtering across SFT, RL, and repairs
    kept_cons_fids = {f["family_id"] for f in kept_cons}
    blocked_cons_fids = {f["family_id"] for f in families} - kept_cons_fids
    filtered_cons = filter_blocked_records(sft_rows, rl_rows, repair_rows, blocked_cons_fids)
    if len(filtered_cons["sft"]) != 222 or len(filtered_cons["rl"]) != 222 or len(filtered_cons["repairs"]) != 31:
        raise ValueError(
            f"Filtered conservative counts mismatch: { {k: len(v) for k, v in filtered_cons.items()} }"
        )
    if any(r["family_id"] in blocked_cons_fids for k in ("sft", "rl", "repairs") for r in filtered_cons[k]):
        raise ValueError("Blocked family leaked into filtered conservative records")

    # Training supply breakdown by track (198 surviving = 110 holdout-eligible + 88 holdout-ineligible)
    retained_ids = {r["id"] for r in retained_training_only}
    supply_by_track: dict[str, dict[str, Any]] = {}
    for track in ("algo_unit", "context_unit"):
        t_fams = [f for f in kept_cons if f["track"] == track]
        elig_fams = [f for f in t_fams if f["eligible_for_holdout"]]
        inelig_fams = [f for f in t_fams if not f["eligible_for_holdout"]]
        reason_counts: Counter[str] = Counter()
        batch_counts: Counter[str] = Counter()
        for f in inelig_fams:
            members = f["members"]
            has_rep = any(m.get("repaired") for m in members)
            has_indep_pass = any(m.get("independently_verified") for m in members)
            has_retained = any(m["id"] in retained_ids for m in members)
            if has_retained:
                reason_counts["reviewed_retained_b23_train_only"] += 1
            elif has_indep_pass:
                reason_counts["mixed_eligibility_or_repaired_sibling"] += 1
            elif has_rep:
                reason_counts["repaired_train_only"] += 1
            else:
                reason_counts["unrepaired_indep_fail_train_only"] += 1
            batches = sorted({str(m.get("batch_id", "pilot")) for m in members})
            batch_counts["+".join(batches)] += 1
        supply_by_track[track] = {
            "surviving_families": len(t_fams),
            "surviving_rows": sum(len(f["members"]) for f in t_fams),
            "holdout_eligible_families": len(elig_fams),
            "holdout_eligible_rows": sum(len(f["members"]) for f in elig_fams),
            "holdout_ineligible_families": len(inelig_fams),
            "holdout_ineligible_rows": sum(len(f["members"]) for f in inelig_fams),
            "holdout_ineligible_by_reason": dict(reason_counts),
            "holdout_ineligible_by_batch": dict(batch_counts),
        }

    return {
        "final_exclusions_only": s_excl,
        "final_conservative": s_cons,
        "surviving_38_context_members_sha256": m_sha,
        "surviving_38_context_families_sha256": f_sha,
        "filtered_conservative_counts": {k: len(v) for k, v in filtered_cons.items()},
        "blocked_conservative_family_count": len(blocked_cons_fids),
        "training_supply_by_track": supply_by_track,
        "surviving_38_context_member_ids": sorted(m["id"] for m in surv_ctx_members),
    }


def replay_quality_gate_on_screens(
    sft_rows: list[dict[str, Any]],
    screen_106_rows: list[dict[str, Any]],
    context_final_flags: list[dict[str, str]],
    screen_95_rows: list[dict[str, Any]],
    numeric_final_flags: list[dict[str, str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Replay the offline quality gate on all 106 context and 95 numeric screens with per-ID reasons."""
    by_id = {r["id"]: r for r in sft_rows}

    def _run_one_track(
        screen_rows: list[dict[str, Any]],
        final_flags: list[dict[str, str]],
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        flag_by_id = {f["id"]: f["decision"] for f in final_flags}
        blocked_fams = {f["family_id"] for f in final_flags}
        out_rows: list[dict[str, Any]] = []
        matrix: Counter[str] = Counter()
        by_class: dict[str, Counter[str]] = defaultdict(Counter)
        for rec in screen_rows:
            rid = rec["id"]
            row = by_id[rid]
            gate = check_sft_record(row)
            if rid in flag_by_id:
                truth = flag_by_id[rid]
            elif row["family_id"] in blocked_fams:
                truth = "sibling_blocked"
            else:
                truth = "survive"
            matrix[f"{truth}__{gate.status}"] += 1
            for dc in gate.defect_classes:
                by_class[dc][f"{truth}__{gate.status}"] += 1
            out_rows.append({
                "id": rid,
                "family_id": row["family_id"],
                "track": row["track"],
                "source_sha256": fingerprint(row),
                "adjudication": truth,
                "gate_status": gate.status,
                "defect_classes": gate.defect_classes,
                "reject_reasons": gate.reject_reasons,
                "review_reasons": gate.review_reasons,
            })
        summary = {
            "total": len(out_rows),
            "matrix": dict(sorted(matrix.items())),
            "by_defect_class": {k: dict(sorted(v.items())) for k, v in sorted(by_class.items())},
        }
        return out_rows, summary

    ctx_replay, ctx_sum = _run_one_track(screen_106_rows, context_final_flags)
    num_replay, num_sum = _run_one_track(screen_95_rows, numeric_final_flags)

    # Assert required detection criteria from the brief (evaluated via adjudications, no ID-specific rules in gate)
    ctx_by_id = {r["id"]: r for r in ctx_replay}
    num_by_id = {r["id"]: r for r in num_replay}
    if ctx_by_id["r4_q2_000289"]["gate_status"] != "reject":
        raise ValueError("Full-answer disclosure case r4_q2_000289 must be rejected by quality gate")
    for hid in ORIGINAL_10_HIDDEN_INTERFACES:
        if ctx_by_id[hid]["gate_status"] not in ("reject", "review"):
            raise ValueError(f"Original hidden-interface case {hid} was missed by quality gate")
    if ctx_by_id["r4_q2_000871"]["gate_status"] != "pass":
        raise ValueError("Passing validation control r4_q2_000871 must pass quality gate")
    if ctx_by_id["r4_q2_000474"]["gate_status"] not in ("reject", "review"):
        raise ValueError("Contract-defect case r4_q2_000474 must be flagged or reviewed by quality gate")
    for ctrl in ("r4_q2_000337", "r4_q2_000504"):
        if num_by_id[ctrl]["gate_status"] != "pass":
            raise ValueError(f"Passing numeric control {ctrl} must pass quality gate")

    return ctx_replay, num_replay, {"context_106": ctx_sum, "numeric_95": num_sum}


# ---------------------------------------------------------------------------
# New Isolated Docker Diagnostic Probes (000922, 001063 + 000871 control)
# ---------------------------------------------------------------------------

PROBE_SPECS: dict[str, dict[str, str]] = {
    "r4_q2_000871": {
        "role": "control",
        "expectation": "Throws AuditError.pageOutOfRange for observedPages: [Int.max] on declaredPageCount: 3.",
        "probe_tests": """
do {
    _ = try VolumeAuditor().audit(ScannedVolume(declaredPageCount: 3, observedPages: [Int.max]))
    assertionFailure("Expected pageOutOfRange")
} catch let e as AuditError {
    assert(e == .pageOutOfRange)
    print("CTRL_OK=pageOutOfRange")
} catch {
    assertionFailure("Unexpected error: \\(error)")
}
""".strip(),
    },
    "r4_q2_000922": {
        "role": "quarantined_cancellation_probe",
        "expectation": "Vector3<Int>(0, Int.max, 2).cross(Vector3<Int>(0, Int.max, 2)) must yield Vector3<Int>(0, 0, 0) without trapping.",
        "probe_tests": """
let v = Vector3<Int>(0, Int.max, 2)
let res = v.cross(v)
print("CROSS_RES=\\(String(describing: res))")
assert(res == Vector3<Int>(0, 0, 0))
""".strip(),
    },
    "r4_q2_001063": {
        "role": "surviving_validation_order_probe",
        "expectation": "A later match with an unknown team ('Ghost') must throw StandingsError.unknownTeam('Ghost') before an earlier valid match adds 3 points to initial Int.max.",
        "probe_tests": """
let alpha = Team(name: "Alpha", points: Int.max, goalsFor: 0, goalsAgainst: 0)
let beta = Team(name: "Beta", points: 0, goalsFor: 0, goalsAgainst: 0)
let projector = StandingsProjector(teams: [alpha, beta])
do {
    _ = try projector.project(matches: [
        Match(home: "Alpha", away: "Beta", homeGoals: 1, awayGoals: 0),
        Match(home: "Alpha", away: "Ghost", homeGoals: 0, awayGoals: 0)
    ])
    print("GOT=NO_THROW")
    assertionFailure("Expected unknownTeam")
} catch let e as StandingsError {
    print("GOT=\\(e)")
    assert(e == .unknownTeam("Ghost"))
} catch {
    print("GOT=OTHER:\\(error)")
    assertionFailure("Unexpected error")
}
""".strip(),
    },
}


def _run_swift_pair(pool: CompilePool, context: str, solution: str, tests: str) -> list[dict[str, Any]]:
    """Compile once in pinned read-only network-disabled Docker Swift 5 -Onone and run twice."""
    source = assemble_unit_test_swift(
        solution=strip_fences(solution), tests=tests, context=context
    )
    comp = pool.compile(source, flags=FLAGS_SWIFT5)
    runs: list[dict[str, Any]] = []
    try:
        if not comp.ok or comp.job_dir is None:
            for _ in range(2):
                runs.append({
                    "compile_ok": False,
                    "run_status": "compile_error",
                    "exit_code": 1,
                    "stdout": "",
                    "stderr": comp.stderr[:500],
                })
            return runs
        for _ in range(2):
            rr = run_binary(comp.job_dir, image=DEFAULT_IMAGE, run_timeout_s=10)
            runs.append({
                "compile_ok": True,
                "run_status": rr.status,
                "exit_code": rr.exit_code,
                "stdout": rr.stdout.strip(),
                "stderr": rr.stderr.strip()[:500],
            })
    finally:
        cleanup_job(comp.job_dir)
    return runs


def run_hardening_probes(sft_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Execute the required 2x isolated Docker Swift 5 -Onone probes and control."""
    by_id = {r["id"]: r for r in sft_rows}
    probes_out: dict[str, Any] = {}
    with CompilePool(workers=1, image=DEFAULT_IMAGE) as pool:
        for rid, spec in PROBE_SPECS.items():
            row = by_id[rid]
            orig_runs = _run_swift_pair(pool, row["context"], row["assistant"], row["tests"])
            probe_runs = _run_swift_pair(pool, row["context"], row["assistant"], spec["probe_tests"])
            probes_out[rid] = {
                "id": rid,
                "family_id": row["family_id"],
                "source_sha256": fingerprint(row),
                "role": spec["role"],
                "expectation": spec["expectation"],
                "probe_tests": spec["probe_tests"],
                "original_runs": orig_runs,
                "probe_runs": probe_runs,
            }
    return {
        "docker_image": DEFAULT_IMAGE,
        "swift_flags": list(FLAGS_SWIFT5),
        "sandbox_isolation": {
            "network": "none",
            "read_only_root": True,
            "runs_per_check": 2,
        },
        "probes": probes_out,
    }


def validate_hardening_probes(sft_rows: list[dict[str, Any]], probe_evidence: dict[str, Any]) -> dict[str, Any]:
    """Fail-closed validation of saved hardening probe evidence."""
    if probe_evidence.get("docker_image") != DEFAULT_IMAGE:
        raise ValueError("Unexpected Docker image in hardening probe evidence")
    if probe_evidence.get("swift_flags") != ["-swift-version", "5", "-Onone"]:
        raise ValueError("Unexpected Swift flags in hardening probe evidence")
    iso = probe_evidence.get("sandbox_isolation", {})
    if iso.get("network") != "none" or iso.get("read_only_root") is not True or iso.get("runs_per_check") != 2:
        raise ValueError(f"Sandbox isolation violated in hardening probe evidence: {iso}")

    by_id = {r["id"]: r for r in sft_rows}
    probes = probe_evidence.get("probes", {})
    if set(probes) != set(PROBE_SPECS):
        raise ValueError(f"Hardening probe IDs mismatch: {sorted(probes)}")

    outcomes: dict[str, dict[str, Any]] = {}
    for rid, prec in probes.items():
        row = by_id[rid]
        if prec.get("family_id") != row["family_id"] or prec.get("source_sha256") != fingerprint(row):
            raise ValueError(f"Stale or mismatched hardening probe digest for {rid}")
        _validate_run_pair(prec.get("original_runs"), "original_runs", rid, require_ok=True)
        require_ok = rid == "r4_q2_000871"
        st, code, out = _validate_run_pair(prec.get("probe_runs"), "probe_runs", rid, require_ok=require_ok)
        outcomes[rid] = {"role": prec.get("role"), "run_status": st, "exit_code": code, "stdout": out}
    return outcomes


def validate_hardening_manifest(hardening_dir: Path = HARDENING_DIR) -> dict[str, str]:
    """Verify checksummed checkpoint6_hardening artifacts fail-closed."""
    sha_path = hardening_dir / "sha256.json"
    if not sha_path.exists():
        raise ValueError("Missing checkpoint6_hardening/sha256.json")
    checksums = read(sha_path)
    if set(checksums) != REQUIRED_HARDENING_FILES:
        raise ValueError(f"Hardening manifest entry set mismatch: {sorted(checksums)}")
    for name, expected in checksums.items():
        fp = hardening_dir / name
        if not fp.exists() or file_sha256(fp) != expected:
            raise ValueError(f"checkpoint6_hardening file checksum mismatch: {name}")
    return checksums


def _load_all_base_layers(
    base: Path = BASE,
    batch23_decision_path: Path = BATCH23_DECISION_FILE,
    numeric_decision_path: Path = NUMERIC_DECISION_FILE,
) -> dict[str, Any]:
    """Load and verify all preceding Checkpoint 6, Batch 2/3, numeric, and context audit layers."""
    snap6_info = verify_checkpoint6_snapshot(base)
    verify_checkpoint2(base, resuming=True)
    rules_info = verify_frozen_rules()
    report6, awaiting6, next_wave6, _ = inspect_batch6(base, check_overlaps=True)
    if awaiting6 or next_wave6 or report6["stop_reason"] != "track_targets_met":
        raise ValueError("Historical Batch 6 terminal stop state changed")

    b2_rows, b3_open, open_58_ids = verify_batch23_queues(base)
    validate_context_manifest(base / "checkpoint6_context_audit")

    records = reconcile_continuation(base, base / "r4_batch6_queue.jsonl")
    snap5 = base / "checkpoint5_partial_snapshot"
    pairs = {
        k: _read_jsonl(snap5 / f"r4_pilot_reconciled_{k}.jsonl") + records[k]
        for k in ("sft", "rl", "repairs")
    }
    check_pairs(**pairs)

    evidence5 = read(base / "checkpoint5_audit/audit_evidence.json")
    audit_decisions5 = _read_jsonl(base / "checkpoint5_audit/audit_decisions.jsonl")
    actionable_audit5, _ = validate_audit_decisions(pairs["sft"], evidence5, audit_decisions5)
    b5_blocked = _batch5_blocked_flags(pairs["sft"], _read_jsonl(base / "r4_batch5_review_queue.jsonl"))
    b6_revs = _read_jsonl(base / BATCH6_REVIEW)
    b6_accepted = {r["id"] for r in b6_revs if r["decision"] == "accept"}
    b6_fresh = {r["id"]: r for r in pairs["sft"] if r.get("batch_id") == 6}
    b6_blocked = [
        {"id": k, "family_id": b6_fresh[k]["family_id"], "decision": "exclude"}
        for k in b6_fresh if k not in b6_accepted
    ]
    base_flags = prior_flags(base) + b5_blocked + actionable_audit5 + b6_blocked

    c6_decisions = _read_jsonl(base / "checkpoint6_review/checkpoint6_decisions.jsonl")
    b23_orig = _read_jsonl(base / "checkpoint6_review/batch23_dispositions.jsonl")
    c6_flags = validate_checkpoint6_decisions(pairs["sft"], b6_revs, c6_decisions)
    validate_batch23_dispositions(
        pairs["sft"], pairs["rl"], records["state"], pairs["repairs"], b2_rows, b3_open, b23_orig
    )
    final_b23_actionable, final_b23_retained = validate_batch23_final_decision(
        pairs["sft"], b23_orig, open_58_ids, decision_path=batch23_decision_path, base=base
    )
    prior_and_b23_flags = base_flags + c6_flags + final_b23_actionable

    target_95, _ = extract_target_95(pairs["sft"], prior_and_b23_flags)
    orig_num_decs = _read_jsonl(base / "checkpoint6_numeric_audit/numeric_audit_decisions.jsonl")
    screen_95 = _read_jsonl(base / "checkpoint6_numeric_audit/screen_95.jsonl")
    validate_numeric_audit(
        target_95,
        screen_95,
        read(base / "checkpoint6_numeric_audit/probe_evidence.json"),
        orig_num_decs,
    )
    numeric_final_flags = validate_numeric_final_decision(
        pairs["sft"], orig_num_decs, decision_path=numeric_decision_path, base=base
    )

    target_106, _ = extract_target_106_context(pairs["sft"], prior_and_b23_flags + numeric_final_flags)
    ctx_dir = base / "checkpoint6_context_audit"
    screen_106 = _read_jsonl(ctx_dir / "screen_106.jsonl")
    ctx_probe_ev = read(ctx_dir / "probe_evidence.json")
    orig_ctx_decs = _read_jsonl(ctx_dir / "context_audit_decisions.jsonl")
    validate_context_audit(target_106, screen_106, ctx_probe_ev, orig_ctx_decs)

    return {
        "snap6_info": snap6_info,
        "rules_info": rules_info,
        "pairs": pairs,
        "prior_and_b23_flags": prior_and_b23_flags,
        "final_b23_retained": final_b23_retained,
        "numeric_final_flags": numeric_final_flags,
        "screen_95": screen_95,
        "target_106": target_106,
        "screen_106": screen_106,
        "ctx_probe_ev": ctx_probe_ev,
        "orig_ctx_decs": orig_ctx_decs,
    }


def build_hardening_artifacts(
    base: Path = BASE,
    hardening_dir: Path = HARDENING_DIR,
    context_decision_path: Path = CONTEXT_DECISION_FILE,
) -> dict[str, Any]:
    """Run reconciliation, offline replay, and required 2x Docker probes; write checksummed artifacts."""
    layers = _load_all_base_layers(base=base)
    ctx_final_flags, ctx_final_stats = validate_context_final_decision(
        layers["target_106"],
        layers["screen_106"],
        layers["orig_ctx_decs"],
        decision_path=context_decision_path,
        base=base,
    )
    recount = apply_final_context_decision(
        layers["pairs"]["sft"],
        layers["pairs"]["rl"],
        layers["pairs"]["repairs"],
        layers["prior_and_b23_flags"],
        layers["numeric_final_flags"],
        ctx_final_flags,
        layers["final_b23_retained"],
        layers["ctx_probe_ev"],
    )
    ctx_replay, num_replay, replay_summary = replay_quality_gate_on_screens(
        layers["pairs"]["sft"],
        layers["screen_106"],
        ctx_final_flags,
        layers["screen_95"],
        layers["numeric_final_flags"],
    )
    probe_ev = run_hardening_probes(layers["pairs"]["sft"])
    probe_outcomes = validate_hardening_probes(layers["pairs"]["sft"], probe_ev)

    hardening_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(hardening_dir / "replay_106_context.jsonl", ctx_replay)
    _write_jsonl(hardening_dir / "replay_95_numeric.jsonl", num_replay)
    (hardening_dir / "probe_evidence.json").write_text(
        json.dumps(probe_ev, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    summary_payload = {
        "context_audit_manifest_sha256": CONTEXT_AUDIT_MANIFEST_SHA256,
        "context_decision_file_sha256": CONTEXT_DECISION_FILE_SHA256,
        "numeric_decision_file_sha256": NUMERIC_DECISION_FILE_SHA256,
        "context_final_stats": ctx_final_stats,
        "recount": recount,
        "replay_summary": replay_summary,
        "probe_outcomes": probe_outcomes,
    }
    (hardening_dir / "hardening_summary.json").write_text(
        json.dumps(summary_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    checksums = {
        name: file_sha256(hardening_dir / name) for name in sorted(REQUIRED_HARDENING_FILES)
    }
    (hardening_dir / "sha256.json").write_text(
        json.dumps(checksums, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return {
        "hardening_manifest_sha256": file_sha256(hardening_dir / "sha256.json"),
        "checksums": checksums,
        "summary": summary_payload,
    }


def verify_all(
    base: Path = BASE,
    hardening_dir: Path = HARDENING_DIR,
    context_decision_path: Path = CONTEXT_DECISION_FILE,
) -> dict[str, Any]:
    """Read-only $0 verification of final context decision, replay, probes, and all integrity checks."""
    layers = _load_all_base_layers(base=base)
    ctx_final_flags, ctx_final_stats = validate_context_final_decision(
        layers["target_106"],
        layers["screen_106"],
        layers["orig_ctx_decs"],
        decision_path=context_decision_path,
        base=base,
    )
    recount = apply_final_context_decision(
        layers["pairs"]["sft"],
        layers["pairs"]["rl"],
        layers["pairs"]["repairs"],
        layers["prior_and_b23_flags"],
        layers["numeric_final_flags"],
        ctx_final_flags,
        layers["final_b23_retained"],
        layers["ctx_probe_ev"],
    )
    ctx_replay, num_replay, replay_summary = replay_quality_gate_on_screens(
        layers["pairs"]["sft"],
        layers["screen_106"],
        ctx_final_flags,
        layers["screen_95"],
        layers["numeric_final_flags"],
    )

    checksums = validate_hardening_manifest(hardening_dir)
    saved_ctx_replay = _read_jsonl(hardening_dir / "replay_106_context.jsonl")
    saved_num_replay = _read_jsonl(hardening_dir / "replay_95_numeric.jsonl")
    if saved_ctx_replay != ctx_replay or saved_num_replay != num_replay:
        raise ValueError("Saved quality-gate replay differs from live deterministic replay")
    probe_ev = read(hardening_dir / "probe_evidence.json")
    probe_outcomes = validate_hardening_probes(layers["pairs"]["sft"], probe_ev)

    return {
        "checkpoint6_snapshot": layers["snap6_info"],
        "frozen_rules": layers["rules_info"],
        "hardening_manifest_sha256": file_sha256(hardening_dir / "sha256.json"),
        "hardening_checksums": checksums,
        "context_final_stats": ctx_final_stats,
        "recount": recount,
        "replay_summary": replay_summary,
        "probe_outcomes": probe_outcomes,
    }


def validate_hardening_decision_overlay(
    base: Path = BASE,
    hardening_dir: Path = HARDENING_DIR,
    context_decision_path: Path = CONTEXT_DECISION_FILE,
    overlay_path: Path = HARDENING_DECISION_FILE,
) -> dict[str, Any]:
    """Fail-closed validation of Astra's hardening decision overlay (000922 & 001063 -> exclude, 72/37).

    Preserves the original hardening replay and verifies all pinned hashes, exact IDs, prior
    dispositions, source fingerprints, 2x Docker probe evidence, and both 72/48 and 72/37 recounts.
    """
    if not overlay_path.exists() or file_sha256(overlay_path) != HARDENING_DECISION_FILE_SHA256:
        raise ValueError("round4_s2_hardening_decision.json missing or digest mismatch")
    if file_sha256(hardening_dir / "sha256.json") != HARDENING_MANIFEST_SHA256:
        raise ValueError("checkpoint6_hardening/sha256.json digest mismatch")
    if file_sha256(hardening_dir / "probe_evidence.json") != HARDENING_PROBE_EVIDENCE_SHA256:
        raise ValueError("checkpoint6_hardening/probe_evidence.json digest mismatch")

    layers = _load_all_base_layers(base=base)
    ctx_final_flags, _ = validate_context_final_decision(
        layers["target_106"],
        layers["screen_106"],
        layers["orig_ctx_decs"],
        decision_path=context_decision_path,
        base=base,
    )
    apply_final_context_decision(
        layers["pairs"]["sft"],
        layers["pairs"]["rl"],
        layers["pairs"]["repairs"],
        layers["prior_and_b23_flags"],
        layers["numeric_final_flags"],
        ctx_final_flags,
        layers["final_b23_retained"],
        layers["ctx_probe_ev"],
    )
    ctx_replay, num_replay, _ = replay_quality_gate_on_screens(
        layers["pairs"]["sft"],
        layers["screen_106"],
        ctx_final_flags,
        layers["screen_95"],
        layers["numeric_final_flags"],
    )
    validate_hardening_manifest(hardening_dir)
    if (
        _read_jsonl(hardening_dir / "replay_106_context.jsonl") != ctx_replay
        or _read_jsonl(hardening_dir / "replay_95_numeric.jsonl") != num_replay
    ):
        raise ValueError("Saved quality-gate replay differs from live deterministic replay")
    probe_ev = read(hardening_dir / "probe_evidence.json")
    probes = validate_hardening_probes(layers["pairs"]["sft"], probe_ev)

    overlay = read(overlay_path)
    if overlay.get("context_decision_sha256") != CONTEXT_DECISION_FILE_SHA256:
        raise ValueError("Overlay context_decision_sha256 mismatch")
    if overlay.get("hardening_manifest_sha256") != HARDENING_MANIFEST_SHA256:
        raise ValueError("Overlay hardening_manifest_sha256 mismatch")
    if overlay.get("probe_evidence_sha256") != HARDENING_PROBE_EVIDENCE_SHA256:
        raise ValueError("Overlay probe_evidence_sha256 mismatch")

    sft_by_id = {r["id"]: r for r in layers["pairs"]["sft"]}
    ctx_flag_by_id = {f["id"]: f["decision"] for f in ctx_final_flags}
    prior_all_flags = layers["prior_and_b23_flags"] + layers["numeric_final_flags"] + ctx_final_flags
    all_families = cluster_candidate_families(layers["pairs"]["sft"], strict_lineage=True)
    pre_kept, _ = review_families(all_families, prior_all_flags)
    pre_elig_ctx_ids = {
        m["id"]
        for fam in pre_kept
        if fam["track"] == "context_unit" and fam["eligible_for_holdout"]
        for m in fam["members"]
    }

    changes = overlay.get("changes", [])
    expected_changes = {
        "r4_q2_000922": ("quarantine", "exclude"),
        "r4_q2_001063": ("eligible", "exclude"),
    }
    if len(changes) != 2 or {c.get("id") for c in changes} != set(expected_changes):
        raise ValueError(f"Unexpected hardening overlay changes: {[c.get('id') for c in changes]}")

    overlay_flags: list[dict[str, str]] = []
    for ch in changes:
        rid = ch["id"]
        exp_prior, exp_dec = expected_changes[rid]
        row = sft_by_id.get(rid)
        if row is None:
            raise ValueError(f"Overlay ID missing from SFT corpus: {rid}")
        if (
            ch.get("family_id") != row["family_id"]
            or ch.get("source_sha256") != fingerprint(row)
            or ch.get("prior") != exp_prior
            or ch.get("decision") != exp_dec
        ):
            raise ValueError(f"Hardening overlay validation failed for {rid}")
        if exp_prior == "quarantine" and ctx_flag_by_id.get(rid) != "quarantine":
            raise ValueError(f"Expected prior quarantine for {rid}")
        if exp_prior == "eligible" and (rid in ctx_flag_by_id or rid not in pre_elig_ctx_ids):
            raise ValueError(f"Expected prior eligible context status for {rid}")
        overlay_flags.append({"id": rid, "family_id": row["family_id"], "decision": exp_dec})

    # Verify probe evidence for control 000871 and both excluded witnesses
    if (
        probes["r4_q2_000871"]["run_status"] != "ok"
        or probes["r4_q2_000871"]["exit_code"] != 0
        or probes["r4_q2_000922"]["run_status"] != "nonzero"
        or probes["r4_q2_001063"]["run_status"] != "nonzero"
    ):
        raise ValueError("Hardening probe evidence failed expected control/trap outcomes")

    # Recount both views after applying overlay
    base_prior = layers["prior_and_b23_flags"] + layers["numeric_final_flags"]
    ctx_excl_only = [f for f in ctx_final_flags if f["decision"] == "exclude"]
    _, summary_excl_only = review_families(all_families, base_prior + ctx_excl_only + overlay_flags)
    if summary_excl_only != overlay["context_exclusions_only"]:
        raise ValueError(f"Overlay context_exclusions_only recount mismatch: {summary_excl_only}")

    # Merge conservative flags: upgrade 000922 from quarantine -> exclude and add 001063 -> exclude
    overlay_ids = {f["id"] for f in overlay_flags}
    merged_ctx_flags = [f for f in ctx_final_flags if f["id"] not in overlay_ids] + overlay_flags
    all_conservative_flags = base_prior + merged_ctx_flags
    kept_cons, summary_cons = review_families(all_families, all_conservative_flags)
    if summary_cons != overlay["conservative"]:
        raise ValueError(f"Overlay conservative recount mismatch: {summary_cons}")

    surv_ctx_fams = sorted(
        fam["family_id"]
        for fam in kept_cons
        if fam["track"] == "context_unit" and fam["eligible_for_holdout"]
    )
    surv_ctx_mems = sorted(
        m["id"]
        for fam in kept_cons
        if fam["track"] == "context_unit" and fam["eligible_for_holdout"]
        for m in fam["members"]
    )
    if (
        _id_list_sha256(surv_ctx_mems) != SURVIVING_37_CTX_MEMBERS_SHA256
        or _id_list_sha256(surv_ctx_fams) != SURVIVING_37_CTX_FAMILIES_SHA256
        or overlay.get("surviving_context_members_sha256") != SURVIVING_37_CTX_MEMBERS_SHA256
        or overlay.get("surviving_context_families_sha256") != SURVIVING_37_CTX_FAMILIES_SHA256
    ):
        raise ValueError("Surviving 37-context member/family list SHA-256 mismatch")

    kept_cons_fids = {fam["family_id"] for fam in kept_cons}
    blocked_cons_fids = {fam["family_id"] for fam in all_families} - kept_cons_fids
    filtered = filter_blocked_records(
        layers["pairs"]["sft"],
        layers["pairs"]["rl"],
        layers["pairs"]["repairs"],
        blocked_cons_fids,
    )
    check_pairs(**filtered)
    if any(r["family_id"] in blocked_cons_fids for k in ("sft", "rl", "repairs") for r in filtered[k]):
        raise ValueError("Blocked family leaked into filtered conservative records")
    if len(filtered["sft"]) != 221 or len(filtered["rl"]) != 221 or len(filtered["repairs"]) != 31:
        raise ValueError(
            f"Unexpected filtered conservative counts: "
            f"{len(filtered['sft'])}/{len(filtered['rl'])}/{len(filtered['repairs'])}"
        )

    return {
        "hardening_decision_sha256": HARDENING_DECISION_FILE_SHA256,
        "hardening_manifest_sha256": HARDENING_MANIFEST_SHA256,
        "probe_evidence_sha256": HARDENING_PROBE_EVIDENCE_SHA256,
        "context_exclusions_only": summary_excl_only,
        "conservative": summary_cons,
        "surviving_37_context_members_sha256": SURVIVING_37_CTX_MEMBERS_SHA256,
        "surviving_37_context_families_sha256": SURVIVING_37_CTX_FAMILIES_SHA256,
        "filtered_conservative_counts": {
            "sft": len(filtered["sft"]),
            "rl": len(filtered["rl"]),
            "repairs": len(filtered["repairs"]),
        },
        "all_conservative_flags": all_conservative_flags,
        "pairs": layers["pairs"],
        "checkpoint6_snapshot": layers["snap6_info"],
        "frozen_rules": layers["rules_info"],
    }


if __name__ == "__main__":
    import sys

    if "--build" in sys.argv:
        print(json.dumps(build_hardening_artifacts(), indent=2))
    else:
        print(json.dumps(verify_all(), indent=2))
