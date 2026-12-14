"""Batch 9 (AUTHORIZED CONTEXT-ONLY PILOT): 60-root Flash pilot with corrected reservations,
strict record/evidence binding, named Swift assembly args, non-generic breadth monitoring,
and complete isolated launcher.

Preserves Checkpoint 8 (`checkpoint8_snapshot/`), Stage 1, Checkpoint 6, and all historical working
copies untouched by isolating Batch 9 state, SFT/RL records, reviews, ledger, and call log under
`data/synth/round4/batch9/`.

Strict bounds (user-approved after all offline fixes and checks pass):
- Start: $2.097725606 (pinned Batch 8 final ledger)
- Cap:   $2.177725606 (+$0.08 exact, including all verification; no reuse of prior headroom)
- Scope: 5 waves of 12 context_unit roots (60 attempts: 10 Generics + 50 non-Generics across 8 categories)
- Model: deepseek-flash only, thinking off, zero repairs, zero retries, no fallback, no truncation
- Reserve: $0.0041 per concurrent root (worst-case 2-call cost $0.0040368 using shared 6,256-token bound)
- Baseline: 75 algorithm / 49 context (pinned Checkpoint 8 control)
- Stops: wave-boundary review gate, >10% R4 duplicates at every 12-attempt boundary, <8% overall
  context yield from 48 onward (<4/48, <5/60), non-generic breadth criterion at 24/36/48, 100
  eligible context cap, verification reserve, and sticky terminal stop persistence.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
import math
from pathlib import Path
import re
import threading
from typing import Any, Callable

from data_gen.dedup import CorpusDedupIndex, HeldOutDedup, file_sha256
from data_gen.deepseek_client import (
    OFF_PEAK_PRICING_PER_1M,
    BudgetExceededError,
    DeepSeekClient,
    InvalidUsageError,
    estimate_cost_usd,
    framed_input_bytes,
    is_off_peak_utc,
    max_prompt_tokens_for_framed_bytes,
)
from data_gen.round3_deepseek_synth import FLAGS_SWIFT5
from data_gen.round4_batch5 import IMAGE, append, fingerprint, read
from data_gen.round4_batch6 import BASE
from data_gen.round4_batch8 import (
    BATCH8_QUEUE,
    BUDGET_FILE as B8_BUDGET_FILE,
    CALL_LOG_FILE as B8_CALL_LOG_FILE,
)
from data_gen.round4_batch8_prep import MAX_FRAMED_INPUT_BYTES
from data_gen.round4_batch9_control import (
    BATCH8_FINAL_USD,
    validate_batch8_control_overlay,
    verify_checkpoint8_snapshot,
)
from data_gen.round4_batch9_prep import (
    BATCH9_OPERATIONS,
    BATCH9_TOTAL,
    BATCH9_WAVE_SIZE,
    CONTEXT_WAVE_MIX,
    build_batch9_items,
    prompt_version_hashes,
)
from data_gen.round4_deepseek_synth import (
    load_prior_v3_index,
    process_one_r4_queue_item,
)
from data_gen.round4_lineage import _audit_overlaps, _read_jsonl
from data_gen.round4_quality import check_pairs, review_families
from data_gen.round4_queue import load_pending_queue_items
from data_gen.round4_split import cluster_candidate_families
from eval.benchmarks import extract_code
from eval.sandbox import CompilePool, cleanup_job, run_binary, swift_version
from scripts.colab_phase1_data import UNIT_PASS_MARKER, assemble_unit_test_swift

STAGE_DIR = BASE / "batch9"
BATCH9_QUEUE = "r4_batch9_queue.jsonl"
STATE_FILE = "r4_batch9_state.jsonl"
SFT_FILE = "r4_batch9_sft.jsonl"
RL_FILE = "r4_batch9_rl.jsonl"
REVIEW_FILE = "r4_batch9_review_queue.jsonl"
MARKER_FILE = "r4_batch9_inflight.json"
STOP_FILE = "r4_batch9_stop.json"
REPORT_FILE = "r4_batch9_report.json"
BUDGET_FILE = "r4_batch9_budget_state.json"
CALL_LOG_FILE = "r4_batch9_call_log.jsonl"
LOCK_FILE = "r4_batch9.lock"

# Pinned digests (revised catalog after 5 replacements + ambiguity fixes; 0 hits across all screens + 74 type names)
CATALOG_SHA256 = "5d85b67539ccb1ef5bc1db3efd070d150b873556212fb5a0a5d428f642f42e70"
APPROVED_60_IDS_SHA256 = "6293c7df7f4914b82109d1742e578ab047b3b6fe146900357bc8080e399011a4"
PINNED_PROMPT_VERSIONS: dict[str, str] = {
    "r4_track_a_system_prompt_sha256": "a9ba3b5123706f2167a0931dc648e916267340dbc6d2276de52ab50652eb8dc4",
    "independent_verifier_system_prompt_sha256": "d68ae26c2a878f2f83df55700a3ddda25faec7c9f264a0ef75af2e4cb006ba1b",
    "batch9_context_contract_sha256": "eccca41311e99324f3a3e9750abf273b0448cc67f8e96fe2f9716a12fdc02021",
    "quality_gate_module_sha256": "bff2e8126e3c1ccb780eaf216aaf29921055153ab8c6c20b828b2837be612a8d",
}

START = BATCH8_FINAL_USD  # 2.097725606
INCREMENT_CAP = 0.08
PROPOSED_INCREMENT_CAP = INCREMENT_CAP  # backwards-compatible alias
CAP = round(START + INCREMENT_CAP, 9)  # 2.177725606
MAX_ATTEMPTS = BATCH9_TOTAL  # 60
WAVE_SIZE = BATCH9_WAVE_SIZE  # 12
DEFAULT_DISPATCH_GROUP = 4
ROOT_RESERVE = 0.0041  # >= $0.0040368 worst-case 2-call cost with 6,256-token shared bound
BASELINE_ALGO = 75
BASELINE_CTX = 49
TRACK_TARGET = 100
EXPECTED_FLASH_OFF_PEAK_RATES = (0.003, 0.15, 0.60)
GENERICS_CATEGORY = "Generics & Where Constraints"
VALID_CONTEXT_CATEGORIES = frozenset(CONTEXT_WAVE_MIX.keys())

# Non-generic breadth thresholds at wave boundaries:
# attempted -> (min_non_generic_gains, min_distinct_non_generic_categories)
NON_GENERIC_BREADTH_THRESHOLDS: dict[int, tuple[int, int]] = {
    24: (2, 2),
    36: (3, 3),
    48: (4, 3),
}

TERMINAL_STOPS = frozenset({
    "duplicate_limit",
    "yield_limit_context",
    "breadth_limit_non_generic",
    "track_targets_met",
    "exhausted",
    "verification_reserve",
})


def _wave_index(seed_id: str) -> int:
    seq = int(seed_id.rsplit("_", 1)[1])
    if not 1621 <= seq <= 1680:
        raise ValueError(f"Seed ID outside Batch 9 range (001621..001680): {seed_id}")
    return (seq - 1621) // WAVE_SIZE + 1


def verify_flash_rates_and_reserve() -> dict[str, Any]:
    """Verify Flash off-peak rates and prove two worst-case calls (using shared 6,256 bound) fit within $0.0041."""
    rates = OFF_PEAK_PRICING_PER_1M.get("deepseek-flash")
    if rates != EXPECTED_FLASH_OFF_PEAK_RATES:
        raise ValueError(
            f"Unexpected deepseek-flash off-peak rates: {rates!r} != {EXPECTED_FLASH_OFF_PEAK_RATES!r}"
        )
    max_prompt_tokens = max_prompt_tokens_for_framed_bytes(MAX_FRAMED_INPUT_BYTES)
    worst_gen = estimate_cost_usd(
        "deepseek-flash", 0, max_prompt_tokens, 2000, is_off_peak=True
    )
    worst_blind = estimate_cost_usd(
        "deepseek-flash", 0, max_prompt_tokens, 1600, is_off_peak=True
    )
    worst_two_calls = round(worst_gen + worst_blind, 7)
    if worst_two_calls > ROOT_RESERVE:
        raise ValueError(
            f"Worst-case 2-call cost ${worst_two_calls:.7f} exceeds root reserve ${ROOT_RESERVE:.6f}"
        )
    return {
        "model": "deepseek-flash",
        "off_peak_rates_per_1m": list(rates),
        "max_framed_input_bytes": MAX_FRAMED_INPUT_BYTES,
        "max_prompt_tokens_bound": max_prompt_tokens,
        "worst_case_gen_usd": round(worst_gen, 7),
        "worst_case_indep_verify_usd": round(worst_blind, 7),
        "worst_case_two_call_usd": worst_two_calls,
        "root_reserve_usd": ROOT_RESERVE,
    }


def verify_pinned_prompts() -> dict[str, str]:
    """Verify Track A prompt, blind verifier, Batch 9 contract, and quality gate match pinned digests."""
    pv = prompt_version_hashes()
    for k, expected in PINNED_PROMPT_VERSIONS.items():
        if pv.get(k) != expected:
            raise ValueError(f"Pinned Batch 9 prompt/gate digest mismatch for {k}: {pv.get(k)} != {expected}")
    return pv


class _Batch9Client(DeepSeekClient):
    """Strict Batch 9 Flash client: 6000-byte framed envelope, shared 6256-token reserve, no retries, fail-closed."""

    def chat(self, *, model, messages, max_tokens, role, thinking=False, **kwargs):
        if thinking:
            raise BudgetExceededError("Batch 9 forbids thinking mode")
        size = framed_input_bytes(messages)
        if (
            model != "deepseek-flash"
            or size > MAX_FRAMED_INPUT_BYTES
            or max_tokens > {"gen": 2000, "indep_verify": 1600}.get(role, 0)
        ):
            raise BudgetExceededError(
                f"Outside reserved Batch 9 Flash envelope (model={model}, role={role}, "
                f"framed_bytes={size}, max_tokens={max_tokens})"
            )
        reply, u = super().chat(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            role=role,
            thinking=False,
            retries=1,
            **kwargs,
        )
        for field in ("prompt_tokens", "cache_hit_tokens", "cache_miss_tokens", "completion_tokens"):
            val = u.get(field)
            if type(val) is not int or val < 0:
                raise InvalidUsageError(f"Unknown or invalid usage field {field!r}: {val!r}")
        if u["prompt_tokens"] <= 0 or u["completion_tokens"] <= 0:
            raise InvalidUsageError(f"Implausible zero token count in Batch 9 usage: {u!r}")
        if u["cache_hit_tokens"] + u["cache_miss_tokens"] != u["prompt_tokens"]:
            raise InvalidUsageError(f"Inconsistent cache split in Batch 9 usage: {u!r}")
        expected_cost = estimate_cost_usd(
            model,
            u["cache_hit_tokens"],
            u["cache_miss_tokens"],
            u["completion_tokens"],
            is_off_peak=True,
        )
        actual_cost = u.get("cost_usd")
        if (
            not isinstance(actual_cost, (int, float))
            or isinstance(actual_cost, bool)
            or not math.isfinite(actual_cost)
            or actual_cost <= 0
            or not math.isclose(float(actual_cost), expected_cost, rel_tol=0, abs_tol=1e-9)
        ):
            raise InvalidUsageError(
                f"Charge mismatch or unknown cost: reported={actual_cost!r} expected={expected_cost!r}"
            )
        return reply, u


def _expected_slots_from_items(items: list[Any]) -> dict[str, dict[str, Any]]:
    return {
        it.seed_id: {
            "seed_id": it.seed_id,
            "root_id": it.root_id,
            "family_id": it.family_id,
            "root_fingerprint": it.root_fingerprint,
            "track": it.track,
            "category": it.category,
            "batch_id": it.batch_id,
            "model": it.model,
        }
        for it in items
    }


def _check_batch9_calls(
    attempts: list[dict[str, Any]],
    calls: list[dict[str, Any]],
    batch8_ledger: dict[str, Any],
    batch9_ledger: dict[str, Any],
    *,
    expected_slots: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Reconcile every Batch 9 charge (gen + every blind verification attempt including failures) against ledgers."""
    by_seed: dict[str, dict[str, Any]] = {}
    for rec in attempts:
        sid = rec.get("seed_id")
        if not isinstance(sid, str) or sid in by_seed:
            raise ValueError(f"Duplicate or invalid seed_id in Batch 9 attempts: {sid!r}")
        if expected_slots is not None:
            slot = expected_slots.get(sid)
            if slot is None:
                raise ValueError(f"Attempt seed_id not in pinned Batch 9 slots: {sid}")
            for field in ("root_id", "family_id", "root_fingerprint", "track", "category", "batch_id"):
                if rec.get(field) != slot[field]:
                    raise ValueError(
                        f"Attempt slot mismatch for {sid}.{field}: {rec.get(field)!r} != {slot[field]!r}"
                    )
            if rec.get("model") != "deepseek-flash" or rec.get("requested_model") not in (None, "deepseek-flash"):
                raise ValueError(f"Unexpected model in Batch 9 attempt {sid}: {rec.get('model')!r}")
        by_seed[sid] = rec

    roles: set[tuple[str, str]] = set()
    total = batch8_ledger["usd_spent_exact"]
    for c in calls:
        if c.get("status") != "ok" or c.get("attempt") != 1 or c.get("charge_uncertain"):
            raise ValueError(f"Unresolved, uncertain, or retried Batch 9 call: {c}")
        seed, role = c.get("seed_id"), c.get("role")
        if (
            seed not in by_seed
            or c.get("root_id") != by_seed[seed]["root_id"]
            or c.get("model") != "deepseek-flash"
            or role not in ("gen", "indep_verify")
            or not c.get("is_off_peak")
            or (seed, role) in roles
            or (role == "indep_verify" and (seed, "gen") not in roles)
        ):
            raise ValueError(f"Unexpected or repeated Batch 9 charge: {seed}/{role}")
        roles.add((seed, role))
        for field in ("cache_hit_tokens", "cache_miss_tokens", "completion_tokens"):
            val = c.get(field)
            if type(val) is not int or val < 0:
                raise ValueError(f"Invalid Batch 9 usage field {field} on {seed}/{role}")
        if c["cache_hit_tokens"] + c["cache_miss_tokens"] <= 0 or c["completion_tokens"] <= 0:
            raise ValueError(f"Implausible zero token count in Batch 9 call log for {seed}/{role}")
        cost = estimate_cost_usd(
            c["model"],
            c["cache_hit_tokens"],
            c["cache_miss_tokens"],
            c["completion_tokens"],
            is_off_peak=True,
        )
        if round(cost, 8) != c.get("cost_usd"):
            raise ValueError(f"Batch 9 logged charge differs from token cost for {seed}/{role}")
        total += cost

    for seed, rec in by_seed.items():
        if (seed, "gen") not in roles:
            raise ValueError(f"Missing Batch 9 gen charge for {seed}")
        if rec.get("repaired") or rec.get("repair_attempted") or rec.get("status") == "exception":
            raise ValueError(f"Disallowed repair or exception in Batch 9 state: {seed}")
        indep_status = rec.get("indep_status")
        if indep_status == "skipped_budget":
            raise ValueError(f"Incomplete blind verification (skipped_budget) for {seed}")

        indep_attempted = rec.get("indep_attempted") is True
        indep_verified = rec.get("independently_verified") is True
        verify_cost = float(rec.get("verify_cost_usd") or 0.0)
        has_attempted_status = indep_status not in (None, "", "skipped", "skipped_repaired")
        blind_attempted = indep_attempted or indep_verified or has_attempted_status or verify_cost > 0.0

        if rec.get("status") == "pass" and not blind_attempted:
            raise ValueError(f"Passing Batch 9 attempt missing blind verification record: {seed}")
        if indep_verified and (not indep_attempted or indep_status != "indep_pass"):
            raise ValueError(
                f"Inconsistent blind verification fields on attempt {seed}: "
                f"verified={indep_verified}, attempted={indep_attempted}, status={indep_status!r}"
            )
        if blind_attempted and (seed, "indep_verify") not in roles:
            raise ValueError(
                f"Missing Batch 9 indep_verify charge for verification attempt {seed} (status={indep_status!r})"
            )
        if not blind_attempted and (seed, "indep_verify") in roles:
            raise ValueError(f"Unexpected Batch 9 indep_verify charge without attempt record for {seed}")

    if batch9_ledger["calls"] != batch8_ledger["calls"] + len(roles) or not math.isclose(
        batch9_ledger["usd_spent_exact"], total, rel_tol=0, abs_tol=1e-10
    ):
        raise ValueError(
            f"Batch 9 ledger differs from Batch 8 + calls: "
            f"ledger={batch9_ledger['usd_spent_exact']} vs expected={total}"
        )
    for k in ("cache_hit_tokens", "cache_miss_tokens", "completion_tokens"):
        if batch9_ledger[k] != batch8_ledger[k] + sum(c[k] for c in calls):
            raise ValueError(f"Batch 9 token count mismatch for {k}")


def _validate_b9_blind_fields(row: dict[str, Any]) -> None:
    """Enforce internal consistency of blind verification, verifier model, repair, and train_only booleans."""
    key = row.get("id")
    if row.get("repaired") is not False:
        raise ValueError(f"Disallowed repaired flag in Batch 9 SFT row {key}: {row.get('repaired')!r}")
    iv = row.get("independently_verified")
    if type(iv) is not bool:
        raise ValueError(f"Non-boolean independently_verified in Batch 9 SFT row {key}: {iv!r}")
    to = row.get("train_only")
    if type(to) is not bool:
        raise ValueError(f"Non-boolean train_only in Batch 9 SFT row {key}: {to!r}")
    verifier = row.get("independent_verifier")
    istatus = row.get("independent_status")
    if iv is True:
        if verifier != "deepseek-flash" or istatus != "indep_pass" or to is not False:
            raise ValueError(
                f"Inconsistent blind-pass evidence on Batch 9 SFT row {key}: "
                f"verifier={verifier!r}, independent_status={istatus!r}, train_only={to!r}"
            )
    else:
        if to is not True or istatus == "indep_pass" or verifier not in ("deepseek-flash", None):
            raise ValueError(
                f"Inconsistent non-verified blind evidence on Batch 9 SFT row {key}: "
                f"verifier={verifier!r}, independent_status={istatus!r}, train_only={to!r}"
            )


def quality_batch9(
    base_sft: list[dict[str, Any]],
    base_conservative_flags: list[dict[str, Any]],
    b9_sft: list[dict[str, Any]],
    b9_reviews: list[dict[str, Any]],
    *,
    b9_rl: list[dict[str, Any]] | None = None,
    b9_attempts: list[dict[str, Any]] | None = None,
    expected_slots: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], int, dict[str, Any]]:
    """Recluster full inventory (434 prior + Batch 9) first, bind all records, preserve every prior survivor."""
    fresh = {r["id"]: r for r in b9_sft}
    if len(fresh) != len(b9_sft):
        raise ValueError("Duplicate seed IDs in Batch 9 SFT file")
    rl_by_id = {r["id"]: r for r in b9_rl} if b9_rl is not None else None
    if rl_by_id is not None and (len(rl_by_id) != len(b9_rl) or set(rl_by_id) != set(fresh)):
        raise ValueError("Batch 9 RL IDs do not match Batch 9 SFT IDs")
    att_by_id = {r["seed_id"]: r for r in b9_attempts} if b9_attempts is not None else None

    for r in b9_sft:
        rid = r["id"]
        if r.get("batch_id") != 9 or r.get("track") != "context_unit":
            raise ValueError(f"Unexpected non-Batch-9 or non-context row in Batch 9 SFT: {rid}")
        if r.get("category") not in VALID_CONTEXT_CATEGORIES:
            raise ValueError(f"Unknown Batch 9 context category for {rid}: {r.get('category')!r}")
        _validate_b9_blind_fields(r)

        if expected_slots is not None:
            slot = expected_slots.get(rid)
            if slot is None:
                raise ValueError(f"Batch 9 SFT row {rid} not in pinned 60-root catalog")
            for field in ("root_id", "family_id", "root_fingerprint", "track", "category"):
                if r.get(field) != slot[field]:
                    raise ValueError(
                        f"Batch 9 SFT slot mismatch for {rid}.{field}: {r.get(field)!r} != {slot[field]!r}"
                    )

        if rl_by_id is not None:
            rl_row = rl_by_id[rid]
            for field in (
                "root_id",
                "family_id",
                "root_fingerprint",
                "track",
                "category",
                "independently_verified",
                "repaired",
                "train_only",
            ):
                if rl_row.get(field) != r.get(field):
                    raise ValueError(
                        f"Batch 9 RL/SFT mismatch for {rid}.{field}: {rl_row.get(field)!r} != {r.get(field)!r}"
                    )

        if att_by_id is not None:
            att = att_by_id.get(rid)
            if att is None or att.get("status") != "pass":
                raise ValueError(f"Batch 9 SFT row {rid} lacks matching passing attempt state")
            for field in (
                "root_id",
                "family_id",
                "root_fingerprint",
                "track",
                "category",
                "independently_verified",
                "repaired",
                "train_only",
            ):
                if att.get(field) != r.get(field):
                    raise ValueError(
                        f"Batch 9 attempt/SFT mismatch for {rid}.{field}: {att.get(field)!r} != {r.get(field)!r}"
                    )
            if att.get("indep_status") != r.get("independent_status"):
                raise ValueError(
                    f"Batch 9 attempt/SFT blind status mismatch for {rid}: "
                    f"{att.get('indep_status')!r} != {r.get('independent_status')!r}"
                )

    # Recluster full combined corpus BEFORE validating review bindings and filtering so a blocked
    # sibling can never promote a family and family_id is verified against the reclustered truth.
    combined_sft = list(base_sft) + list(b9_sft)
    families = cluster_candidate_families(combined_sft, strict_lineage=True)
    by_member_fid = {m["id"]: fam["family_id"] for fam in families for m in fam["members"]}

    checked: set[str] = set()
    for rev in b9_reviews:
        key = rev.get("id")
        if (
            not isinstance(key, str)
            or key in checked
            or key not in fresh
            or rev.get("source_sha256") != fingerprint(fresh[key])
        ):
            raise ValueError(f"Unmatched, stale, or repeated Batch 9 review: {key!r}")
        row = fresh[key]
        if rev.get("track") != row.get("track") or rev.get("track") != "context_unit":
            raise ValueError(
                f"Track mismatch in Batch 9 review for {key}: {rev.get('track')!r} != {row.get('track')!r}"
            )
        if rev.get("family_id") != row.get("family_id") or rev.get("family_id") != by_member_fid[key]:
            raise ValueError(
                f"Family ID mismatch in Batch 9 review for {key}: "
                f"review={rev.get('family_id')!r}, row={row.get('family_id')!r}, reclustered={by_member_fid[key]!r}"
            )
        if "category" in rev and rev.get("category") != row.get("category"):
            raise ValueError(
                f"Category mismatch in Batch 9 review for {key}: {rev.get('category')!r} != {row.get('category')!r}"
            )
        note = rev.get("note")
        if not isinstance(note, str) or not note.strip():
            raise ValueError(f"Missing review note for {key}")
        dec = rev.get("decision")
        if dec == "accept":
            expected_stdout = rev.get("expected_stdout")
            observed_stdout = rev.get("observed_stdout")
            if (
                row.get("independently_verified") is not True
                or row.get("independent_verifier") != "deepseek-flash"
                or row.get("independent_status") != "indep_pass"
                or row.get("repaired") is not False
                or row.get("train_only") is not False
                or rev.get("status") != "pass"
                or not isinstance(rev.get("probe"), str)
                or not rev["probe"].strip()
                or type(rev.get("runs")) is not int
                or rev.get("runs") != 2
                or not isinstance(expected_stdout, str)
                or not isinstance(observed_stdout, list)
                or len(observed_stdout) != 2
                or not all(isinstance(s, str) for s in observed_stdout)
                or observed_stdout[0] != observed_stdout[1]
                or observed_stdout[0] != expected_stdout
            ):
                raise ValueError(f"Missing or inconsistent blind/2x probe evidence for accepted {key}")
        elif dec not in ("exclude", "quarantine"):
            raise ValueError(f"Unknown Batch 9 review decision {dec!r} for {key}")
        checked.add(key)

    decision_by_id = {r["id"]: r["decision"] for r in b9_reviews}
    accepted = {k for k, d in decision_by_id.items() if d == "accept"}

    b9_blocked = [
        {
            "id": k,
            "family_id": by_member_fid[k],
            "decision": decision_by_id[k] if k in checked else "quarantine",
        }
        for k in fresh
        if k not in accepted
    ]
    all_flags = list(base_conservative_flags) + b9_blocked
    kept_families, summary = review_families(families, all_flags)

    # Preserve EVERY prior eligible survivor by family_id, track, AND exact member IDs!
    base_families = cluster_candidate_families(list(base_sft), strict_lineage=True)
    kept_base, base_summary = review_families(base_families, list(base_conservative_flags))
    base_survivors: dict[str, tuple[str, tuple[str, ...]]] = {
        fam["family_id"]: (fam["track"], tuple(sorted(m["id"] for m in fam["members"])))
        for fam in kept_base
        if fam["eligible_for_holdout"]
    }
    kept_eligible: dict[str, tuple[str, tuple[str, ...]]] = {
        fam["family_id"]: (fam["track"], tuple(sorted(m["id"] for m in fam["members"])))
        for fam in kept_families
        if fam["eligible_for_holdout"]
    }
    for fid, expected_sig in sorted(base_survivors.items()):
        actual_sig = kept_eligible.get(fid)
        if actual_sig != expected_sig:
            raise ValueError(
                f"Prior eligible survivor {fid} lost or altered during Batch 9: "
                f"expected={expected_sig!r}, actual={actual_sig!r}"
            )

    if summary["eligible"]["algo_unit"] != BASELINE_ALGO:
        raise ValueError(
            f"Algorithm eligible count changed during context-only Batch 9: "
            f"{summary['eligible']['algo_unit']} != {BASELINE_ALGO}"
        )
    net_new_ctx = summary["eligible"]["context_unit"] - BASELINE_CTX
    if net_new_ctx < 0 or base_summary["eligible"]["context_unit"] != BASELINE_CTX:
        raise ValueError(
            f"Context eligible count regressed below baseline {BASELINE_CTX}: "
            f"{summary['eligible']['context_unit']}"
        )

    # Strict category attribution for every net-new eligible context family
    new_elig_ctx_fams = [
        fam
        for fam in kept_families
        if fam["track"] == "context_unit"
        and fam["eligible_for_holdout"]
        and fam["family_id"] not in base_survivors
    ]
    cat_gains: Counter[str] = Counter()
    for fam in new_elig_ctx_fams:
        member_ids = [m["id"] for m in fam["members"]]
        if not all(mid in fresh for mid in member_ids):
            raise ValueError(
                f"New eligible family {fam['family_id']} contains non-Batch-9 member: {member_ids}"
            )
        cats = {m.get("category") for m in fam["members"]}
        if len(cats) != 1:
            raise ValueError(
                f"Mixed category attribution in Batch 9 family {fam['family_id']}: {sorted(str(c) for c in cats)}"
            )
        cat = next(iter(cats))
        if cat not in VALID_CONTEXT_CATEGORIES:
            raise ValueError(f"Unknown category attribution in Batch 9 family {fam['family_id']}: {cat!r}")
        if expected_slots is not None:
            for mid in member_ids:
                if expected_slots[mid]["category"] != cat:
                    raise ValueError(
                        f"Category attribution for {mid} ({cat!r}) differs from pinned slot "
                        f"({expected_slots[mid]['category']!r})"
                    )
        cat_gains[cat] += 1

    if sum(cat_gains.values()) != net_new_ctx or len(new_elig_ctx_fams) != net_new_ctx:
        raise ValueError(
            f"Category gain total ({sum(cat_gains.values())}) != net new eligible context families ({net_new_ctx})"
        )

    net_new_generics = cat_gains.get(GENERICS_CATEGORY, 0)
    non_generic_cats = {k: v for k, v in sorted(cat_gains.items()) if k != GENERICS_CATEGORY}
    net_new_non_generics = sum(non_generic_cats.values())
    breadth = {
        "net_new_total": net_new_ctx,
        "net_new_generics": net_new_generics,
        "net_new_non_generics": net_new_non_generics,
        "distinct_non_generic_categories": len(non_generic_cats),
        "gains_by_category": dict(sorted(cat_gains.items())),
    }

    awaiting = {k: fresh[k] for k in sorted(fresh.keys() - checked)}
    return summary, awaiting, net_new_ctx, breadth


def compute_dispatch_and_stop(
    *,
    spent: float,
    attempted: int,
    duplicates: int,
    net_new_ctx: int,
    net_new_non_generics: int,
    distinct_non_generic_categories: int,
    active_wave_pending_count: int,
    remaining_dispatchable_count: int,
    awaiting_prior_wave: bool,
    awaiting_any: bool,
    tripped_stop: str | None = None,
    group_size: int = DEFAULT_DISPATCH_GROUP,
    enforce_breadth: bool = True,
) -> tuple[int, str | None, str | None]:
    """Compute (next_dispatch_size, stop_reason, terminal_stop) respecting all Batch 9 rules."""
    if not START <= round(spent, 9) <= CAP:
        raise ValueError(f"Batch 9 cumulative spend ${spent:.9f} outside [{START}, {CAP}]")
    if not 0 <= attempted <= MAX_ATTEMPTS:
        raise ValueError(f"Invalid Batch 9 attempts: {attempted}")
    if group_size < 1 or group_size > WAVE_SIZE:
        raise ValueError(f"Invalid dispatch group_size: {group_size}")

    affordable = int((CAP - spent + 1e-12) / ROOT_RESERVE)
    at_wave_boundary = attempted > 0 and attempted % WAVE_SIZE == 0
    target_met = (BASELINE_CTX + net_new_ctx) >= TRACK_TARGET

    computed_terminal: str | None = None
    if at_wave_boundary and not awaiting_any:
        if duplicates * 10 > attempted:
            computed_terminal = "duplicate_limit"
        elif attempted >= 48 and net_new_ctx * 100 < 8 * attempted:
            computed_terminal = "yield_limit_context"
        elif enforce_breadth and attempted in NON_GENERIC_BREADTH_THRESHOLDS:
            min_ng, min_cats = NON_GENERIC_BREADTH_THRESHOLDS[attempted]
            if net_new_non_generics < min_ng or distinct_non_generic_categories < min_cats:
                computed_terminal = "breadth_limit_non_generic"

    if computed_terminal is None and not awaiting_any:
        if target_met:
            computed_terminal = "track_targets_met"
        elif remaining_dispatchable_count == 0:
            computed_terminal = "exhausted"
        elif affordable == 0:
            computed_terminal = "verification_reserve"

    effective_terminal = tripped_stop or computed_terminal
    if effective_terminal is not None:
        return 0, effective_terminal, effective_terminal

    # Never cross any wave boundary while any review is open, regardless of caller flags.
    if (at_wave_boundary and awaiting_any) or awaiting_prior_wave or (
        remaining_dispatchable_count == 0 and awaiting_any
    ):
        return 0, "review_pending", None

    if affordable == 0:
        if awaiting_any:
            return 0, "review_pending", None
        return 0, "verification_reserve", "verification_reserve"

    n = min(group_size, active_wave_pending_count, remaining_dispatchable_count, affordable)
    return n, None, None


def _read_tripped_stop(stage_dir: Path) -> str | None:
    stop_path = stage_dir / STOP_FILE
    if not stop_path.exists():
        return None
    data = read(stop_path)
    reason = data.get("stop_reason")
    if reason not in TERMINAL_STOPS:
        raise ValueError(f"Corrupt Batch 9 stop record: {reason!r}")
    return reason


def _record_tripped_stop(stage_dir: Path, reason: str, report: dict[str, Any]) -> None:
    stop_path = stage_dir / STOP_FILE
    if stop_path.exists():
        existing = read(stop_path)
        if existing.get("stop_reason") not in TERMINAL_STOPS:
            raise ValueError("Corrupt existing Batch 9 stop record")
        return
    payload = {
        "stop_reason": reason,
        "attempted": report["attempted"],
        "remaining": report["remaining"],
        "duplicates": report["duplicates"],
        "duplicate_rate": report["duplicate_rate"],
        "breadth": report["breadth"],
        "cumulative_usd": report["cumulative_usd"],
        "ceiling_usd": CAP,
        "reviewed_inventory": report["reviewed_inventory"],
    }
    stop_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def stage_batch9(
    base: Path = BASE,
    stage_dir: Path = STAGE_DIR,
    catalog_path: Path = BATCH9_OPERATIONS,
    *,
    overlay: dict[str, Any] | None = None,
) -> Path:
    """Stage separate Batch 9 queue, ledger, and working files without mutating Checkpoint 8 or prior layers."""
    verify_flash_rates_and_reserve()
    verify_pinned_prompts()
    if not catalog_path.exists() or file_sha256(catalog_path) != CATALOG_SHA256:
        raise ValueError("Batch 9 catalog missing or digest mismatch")
    if overlay is None:
        validate_batch8_control_overlay(base=base)
    else:
        verify_checkpoint8_snapshot(base=base)

    snap6 = base / "checkpoint6_snapshot"
    snap8 = base / "checkpoint8_snapshot"
    prefix_path = snap8 / BATCH8_QUEUE
    pilot_path = snap6 / "r4_pilot_roots_v1.json"
    _, new_items = build_batch9_items(prefix_path, pilot_path, catalog_path)
    ids_hash = hashlib.sha256(
        ("\n".join(it.seed_id for it in new_items) + "\n").encode("utf-8")
    ).hexdigest()
    if len(new_items) != MAX_ATTEMPTS or ids_hash != APPROVED_60_IDS_SHA256:
        raise ValueError(f"Approved 60-ID list digest mismatch: {ids_hash}")

    expected_queue_bytes = prefix_path.read_bytes() + "".join(
        json.dumps(item.to_dict(), ensure_ascii=False) + "\n" for item in new_items
    ).encode("utf-8")

    stage_dir.mkdir(parents=True, exist_ok=True)
    queue_path = stage_dir / BATCH9_QUEUE
    if not queue_path.exists():
        queue_path.write_bytes(expected_queue_bytes)
    elif queue_path.read_bytes() != expected_queue_bytes:
        raise ValueError("Staged Batch 9 queue differs from pinned 1,620 prefix + 60-root catalog")

    budget_path = stage_dir / BUDGET_FILE
    call_log_path = stage_dir / CALL_LOG_FILE
    if not budget_path.exists():
        budget_path.write_bytes((snap8 / B8_BUDGET_FILE).read_bytes())
    if not call_log_path.exists():
        call_log_path.write_bytes((snap8 / B8_CALL_LOG_FILE).read_bytes())

    for fname in (STATE_FILE, SFT_FILE, RL_FILE, REVIEW_FILE):
        p = stage_dir / fname
        if not p.exists():
            p.write_text("", encoding="utf-8")

    return queue_path


def inspect(
    base: Path = BASE,
    stage_dir: Path = STAGE_DIR,
    *,
    catalog_path: Path = BATCH9_OPERATIONS,
    group_size: int = DEFAULT_DISPATCH_GROUP,
    check_overlaps: bool = False,
    overlay: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], list[Any], list[dict[str, Any]]]:
    """Verify full Batch 9 integrity, reconcile cumulative ledger & reviews, compute next dispatch group."""
    rate_info = verify_flash_rates_and_reserve()
    prompt_info = verify_pinned_prompts()
    if not catalog_path.exists() or file_sha256(catalog_path) != CATALOG_SHA256:
        raise ValueError("Batch 9 catalog missing or digest mismatch")
    if (stage_dir / MARKER_FILE).exists():
        raise ValueError("Unresolved in-flight Batch 9 group. Reconcile manually before restart.")

    ov = overlay if overlay is not None else validate_batch8_control_overlay(base=base)
    snap6 = base / "checkpoint6_snapshot"
    snap8 = base / "checkpoint8_snapshot"
    queue_path = stage_dir / BATCH9_QUEUE
    if not queue_path.exists():
        raise ValueError("Batch 9 queue not staged yet. Run with --stage first.")

    prefix_path = snap8 / BATCH8_QUEUE
    pilot_path = snap6 / "r4_pilot_roots_v1.json"
    _, new_items = build_batch9_items(prefix_path, pilot_path, catalog_path)
    expected_queue_bytes = prefix_path.read_bytes() + "".join(
        json.dumps(item.to_dict(), ensure_ascii=False) + "\n" for item in new_items
    ).encode("utf-8")
    if queue_path.read_bytes() != expected_queue_bytes:
        raise ValueError("Staged Batch 9 queue modified or differs from pinned catalog")

    eligible_60_ids = [it.seed_id for it in new_items]
    ids_hash = hashlib.sha256(("\n".join(eligible_60_ids) + "\n").encode("utf-8")).hexdigest()
    if len(eligible_60_ids) != MAX_ATTEMPTS or ids_hash != APPROVED_60_IDS_SHA256:
        raise ValueError("Approved 60-ID list digest mismatch")
    expected_slots = _expected_slots_from_items(new_items)

    attempts = _read_jsonl(stage_dir / STATE_FILE)
    b9_sft = _read_jsonl(stage_dir / SFT_FILE)
    b9_rl = _read_jsonl(stage_dir / RL_FILE)
    b9_reviews = _read_jsonl(stage_dir / REVIEW_FILE)

    attempted_ids = [r["seed_id"] for r in attempts]
    if len(attempted_ids) != len(set(attempted_ids)):
        raise ValueError("Duplicate seed_id in Batch 9 state (replay detected)")
    if len(attempts) > MAX_ATTEMPTS or not set(attempted_ids).issubset(set(eligible_60_ids)):
        raise ValueError("Unexpected seed_id in Batch 9 state")

    pass_ids = {r["seed_id"] for r in attempts if r["status"] == "pass"}
    if {r["id"] for r in b9_sft} != pass_ids or {r["id"] for r in b9_rl} != pass_ids:
        raise ValueError("Batch 9 SFT/RL records do not match passing state rows")

    combined_pairs = {
        "sft": ov["pairs"]["sft"] + b9_sft,
        "rl": ov["pairs"]["rl"] + b9_rl,
        "repairs": ov["pairs"]["repairs"],
    }
    check_pairs(**combined_pairs)
    if check_overlaps:
        _audit_overlaps(combined_pairs["sft"])

    # Load pending Batch 9 items
    history = _read_jsonl(queue_path)
    excluded_ids = {r["seed_id"] for r in history[:1620]} | set(attempted_ids)
    pending = load_pending_queue_items(
        queue_path,
        attempted_seed_ids=excluded_ids,
        pilot_roots_path=pilot_path,
    )
    if (
        len(pending) + len(attempts) != MAX_ATTEMPTS
        or any(
            it.batch_id != 9 or it.track != "context_unit" or it.model != "deepseek-flash"
            for it in pending
        )
    ):
        raise ValueError("Unexpected pending Batch 9 operation list")

    # Reconcile cumulative ledger and call log strictly against Checkpoint 8
    batch8_ledger = read(snap8 / B8_BUDGET_FILE)
    batch9_ledger = read(stage_dir / BUDGET_FILE)
    old_call_bytes = (snap8 / B8_CALL_LOG_FILE).read_bytes()
    new_call_bytes = (stage_dir / CALL_LOG_FILE).read_bytes()
    if not new_call_bytes.startswith(old_call_bytes):
        raise ValueError("Batch 9 call log prefix differs from Checkpoint 8 snapshot")
    if round(batch8_ledger["usd_spent_exact"], 9) != START:
        raise ValueError(f"Batch 8 ledger start mismatch: {batch8_ledger['usd_spent_exact']}")
    offset = len(old_call_bytes.splitlines())
    calls = _read_jsonl(stage_dir / CALL_LOG_FILE)[offset:]
    _check_batch9_calls(attempts, calls, batch8_ledger, batch9_ledger, expected_slots=expected_slots)

    # Recluster full inventory, bind all records & reviews, preserve every prior survivor
    summary, awaiting, net_new_ctx, breadth = quality_batch9(
        ov["pairs"]["sft"],
        ov["all_conservative_flags"],
        b9_sft,
        b9_reviews,
        b9_rl=b9_rl,
        b9_attempts=attempts,
        expected_slots=expected_slots,
    )

    spent = batch9_ledger["usd_spent_exact"]
    duplicates = sum(r["status"] == "dedup_dropped_r4_dup" for r in attempts)
    tripped_stop = _read_tripped_stop(stage_dir)

    ctx_done = summary["eligible"]["context_unit"] >= TRACK_TARGET or len(attempts) >= MAX_ATTEMPTS
    dispatchable_pending = [] if ctx_done else list(pending)

    if dispatchable_pending:
        active_wave = _wave_index(dispatchable_pending[0].seed_id)
        wave_pending = [it for it in dispatchable_pending if _wave_index(it.seed_id) == active_wave]
        awaiting_prior_wave = any(_wave_index(sid) < active_wave for sid in awaiting)
    else:
        active_wave = None
        wave_pending = []
        awaiting_prior_wave = bool(awaiting)

    n, stop_reason, effective_terminal = compute_dispatch_and_stop(
        spent=spent,
        attempted=len(attempts),
        duplicates=duplicates,
        net_new_ctx=net_new_ctx,
        net_new_non_generics=breadth["net_new_non_generics"],
        distinct_non_generic_categories=breadth["distinct_non_generic_categories"],
        active_wave_pending_count=len(wave_pending),
        remaining_dispatchable_count=len(dispatchable_pending),
        awaiting_prior_wave=awaiting_prior_wave,
        awaiting_any=bool(awaiting),
        tripped_stop=tripped_stop,
        group_size=group_size,
    )

    gate_counts = Counter(r.get("quality_gate_status", "not_run") for r in attempts)
    by_cat_attempts = Counter(r["category"] for r in attempts)
    by_cat_blind = Counter(r["category"] for r in attempts if r.get("independently_verified"))

    report = {
        "batch_id": 9,
        "stage": "context_only_batch9",
        "catalog_sha256": CATALOG_SHA256,
        "approved_60_ids_sha256": APPROVED_60_IDS_SHA256,
        "prompt_versions": prompt_info,
        "rates": rate_info,
        "attempted": len(attempts),
        "remaining": len(pending),
        "remaining_dispatchable": len(dispatchable_pending),
        "active_wave": active_wave,
        "wave_pending": len(wave_pending),
        "dispatch_group_size": group_size,
        "next_dispatch": n,
        "statuses": dict(Counter(r["status"] for r in attempts)),
        "quality_gate_statuses": dict(gate_counts),
        "calls": dict(Counter(c["role"] for c in calls)),
        "duplicates": duplicates,
        "duplicate_rate": round(duplicates / max(len(attempts), 1), 6),
        "blind_passes": sum(bool(r.get("independently_verified")) for r in attempts),
        "reviewed_accepts": sum(r["decision"] == "accept" for r in b9_reviews),
        "reviewed_excludes": sum(r["decision"] == "exclude" for r in b9_reviews),
        "reviewed_quarantines": sum(r["decision"] == "quarantine" for r in b9_reviews),
        "net_new_context_families": net_new_ctx,
        "reviewed_net_yield": round(net_new_ctx / max(len(attempts), 1), 6),
        "breadth": breadth,
        "attempts_by_category": dict(sorted(by_cat_attempts.items())),
        "blind_passes_by_category": dict(sorted(by_cat_blind.items())),
        "awaiting_review": sorted(awaiting),
        "reviewed_inventory": summary,
        "increment_usd": round(spent - START, 9),
        "cumulative_usd": round(spent, 9),
        "ceiling_usd": CAP,
        "remaining_budget_usd": round(CAP - spent, 9),
        "affordable_roots": int((CAP - spent + 1e-12) / ROOT_RESERVE),
        "stop_reason": stop_reason,
        "tripped_stop": effective_terminal,
    }
    return report, awaiting, wave_pending[:n], combined_pairs["sft"]


def generate(
    base: Path,
    stage_dir: Path,
    group: list[Any],
    all_sft_rows: list[dict[str, Any]],
    *,
    client_factory: Callable[..., Any] | None = None,
    pool_factory: Callable[..., Any] | None = None,
    off_peak_check: Callable[[], tuple[bool, str]] | None = None,
    swift_version_check: Callable[..., str] | None = None,
    worker_fn: Callable[..., dict[str, Any]] | None = None,
) -> None:
    """Execute one authorized Flash-only Batch 9 dispatch group with revised prompts + quality gate."""
    if not group:
        raise ValueError("No authorized Batch 9 dispatch remaining or wave review required")
    verify_flash_rates_and_reserve()
    verify_pinned_prompts()
    if any(
        item.batch_id != 9 or item.track != "context_unit" or item.model != "deepseek-flash"
        for item in group
    ):
        raise ValueError("Invalid item in Batch 9 dispatch")

    safe, reason = (off_peak_check or is_off_peak_utc)()
    if not safe:
        raise ValueError(reason)
    version = (swift_version_check or swift_version)(image=IMAGE, backend="docker")
    if "Swift version 6.4" not in version:
        raise ValueError(version)

    # Dedup against public eval, full v3, and ALL Round 4 SFT rows (including blocked rows!)
    public, prior, current = HeldOutDedup(), load_prior_v3_index(), CorpusDedupIndex()
    for row in all_sft_rows:
        current.add_record(row, label=row["id"])

    client = (client_factory or _Batch9Client)(
        max_budget_usd=CAP,
        off_peak_only=True,
        budget_state_path=stage_dir / BUDGET_FILE,
        call_log_path=stage_dir / CALL_LOG_FILE,
    )
    balance = client.get_balance()
    if not balance.get("is_available") or not any(
        item["currency"] == "USD" and float(item["total_balance"]) >= CAP - client.usage.usd_spent
        for item in balance.get("balance_infos", [])
    ):
        raise ValueError("Insufficient available USD balance for Batch 9")
    client.check_gates(additional_reserve_usd=len(group) * ROOT_RESERVE)
    print(
        f"{version} | {reason} | funds verified | dispatching {len(group)} context_unit roots "
        f"({group[0].seed_id}..{group[-1].seed_id})",
        flush=True,
    )

    lock = threading.Lock()
    make_pool = pool_factory or CompilePool
    run_one = worker_fn or process_one_r4_queue_item
    with make_pool(workers=min(4, len(group)), image=IMAGE) as pool, ThreadPoolExecutor(
        max_workers=len(group)
    ) as executor:
        with (stage_dir / MARKER_FILE).open("x", encoding="utf-8") as f:
            json.dump([item.seed_id for item in group], f)
        futures = [
            executor.submit(
                run_one,
                item,
                client,
                pool,
                public,
                prior,
                current,
                lock,
                max_repairs=0,
                fallback_pro_to_flash=False,
                use_revised_r4_prompts=True,
                enable_quality_gate=True,
            )
            for item in group
        ]
        try:
            for future in as_completed(futures):
                row = future.result()
                if row["status"] == "pass":
                    append(stage_dir / SFT_FILE, row.pop("sft"))
                    append(stage_dir / RL_FILE, row.pop("rl"))
                    row.pop("repair_pair", None)
                append(stage_dir / STATE_FILE, row)
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    (stage_dir / MARKER_FILE).rename(stage_dir / f"r4_batch9_group_{group[0].seed_id}.json")


def _run_probe_twice(pool: CompilePool, context: str, solution: str, probe: str) -> tuple[str, list[str], str]:
    """Compile and run a fresh boundary probe twice in isolated Docker Swift 5 -Onone using named args."""
    ctx_str = "" if not context or context.strip().upper() == "NONE" else context
    src = assemble_unit_test_swift(solution=solution, tests=probe, context=ctx_str)
    comp = pool.compile(src, flags=FLAGS_SWIFT5)
    if not comp.ok:
        cleanup_job(comp.job_dir)
        return "compile_error", [], comp.stderr[:500]
    stdouts: list[str] = []
    try:
        for run_idx in range(2):
            rr = run_binary(comp.job_dir, image=IMAGE, run_timeout_s=5)
            cleaned = "\n".join(
                ln for ln in rr.stdout.splitlines() if ln.strip() != UNIT_PASS_MARKER
            ).strip()
            stdouts.append(cleaned)
            if rr.status != "ok" or UNIT_PASS_MARKER not in rr.stdout:
                prefix = "flaky_run_" if run_idx > 0 else "run_"
                return f"{prefix}{rr.status}", stdouts, (rr.stderr or rr.stdout)[:500]
        if stdouts[0] != stdouts[1]:
            return "flaky_stdout", stdouts, f"Non-deterministic stdout: {stdouts!r}"
        return "pass", stdouts, ""
    finally:
        cleanup_job(comp.job_dir)


def review(
    stage_dir: Path,
    awaiting: dict[str, dict[str, Any]],
    plan: dict[str, dict[str, Any]],
    *,
    pool_factory: Callable[..., Any] | None = None,
    probe_runner: Callable[..., tuple[str, list[str], str]] | None = None,
) -> None:
    """Run two isolated Docker Swift 5 -Onone boundary probes per awaiting candidate. Never alter source tests."""
    if not awaiting or set(plan) != set(awaiting):
        raise ValueError(
            f"Supply one disposition for every awaiting Batch 9 row: expected {sorted(awaiting)}"
        )
    make_pool = pool_factory or CompilePool
    run_probe = probe_runner or _run_probe_twice
    with make_pool(workers=2, image=IMAGE) as pool:
        for key, row in sorted(awaiting.items()):
            entry = plan[key]
            note = str(entry.get("note") or "").strip()
            probe = str(entry.get("probe") or "").strip()
            requested_decision = str(entry.get("decision") or "").strip()
            expected_stdout = entry.get("expected_stdout")
            if not note:
                raise ValueError(f"Missing contract review note for {key}")
            if requested_decision not in ("accept", "exclude", "quarantine"):
                raise ValueError(f"Invalid review decision {requested_decision!r} for {key}")

            status = "contract_rejected" if requested_decision == "exclude" else "quarantined"
            runs: int | None = None
            observed_stdout: list[str] = []
            if probe:
                norm = lambda s: re.sub(r"\s+", "", s)
                if "assert(" not in probe and "assertionFailure(" not in probe:
                    raise ValueError(f"Probe for {key} must contain an assertion")
                if norm(probe) in norm(row["tests"]):
                    raise ValueError(f"Expected a fresh boundary probe not duplicated in source tests for {key}")
                status, observed_stdout, diag = run_probe(
                    pool, row.get("context", ""), extract_code(row["assistant"]), probe
                )
                if "compile_error" in status:
                    raise ValueError(f"Check diagnostic syntax for {key}: {diag[:300]}")
                runs = 2
                if expected_stdout is not None and any(s != expected_stdout for s in observed_stdout):
                    status = "stdout_mismatch"

            if requested_decision == "accept":
                _validate_b9_blind_fields(row)
                if not (
                    status == "pass"
                    and runs == 2
                    and probe
                    and isinstance(expected_stdout, str)
                    and len(observed_stdout) == 2
                    and observed_stdout[0] == observed_stdout[1] == expected_stdout
                    and row.get("independently_verified") is True
                    and row.get("independent_verifier") == "deepseek-flash"
                    and row.get("independent_status") == "indep_pass"
                    and row.get("repaired") is False
                    and row.get("train_only") is False
                ):
                    raise ValueError(
                        f"Cannot accept {key}: status={status}, runs={runs}, "
                        f"indep={row.get('independently_verified')}, indep_status={row.get('independent_status')!r}, "
                        f"stdout={observed_stdout!r}"
                    )
                final_decision = "accept"
            else:
                final_decision = requested_decision

            append(
                stage_dir / REVIEW_FILE,
                {
                    "id": key,
                    "track": row["track"],
                    "category": row["category"],
                    "family_id": row["family_id"],
                    "source_sha256": fingerprint(row),
                    "note": note,
                    "probe": probe,
                    "expected_stdout": expected_stdout,
                    "observed_stdout": observed_stdout,
                    "status": status,
                    "runs": runs,
                    "decision": final_decision,
                },
            )
            print(key, row["category"], status, final_decision, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Round 4 §2 Batch 9 context-only launcher")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--stage", action="store_true", help="Stage separate Batch 9 queue and ledger")
    mode.add_argument("--authorize-paid-batch9-group", action="store_true", help="Dispatch next group")
    mode.add_argument(
        "--authorize-paid-batch9-wave",
        action="store_true",
        help="Complete current 12-root wave in smaller groups, stopping at wave boundary or reserve limit",
    )
    mode.add_argument("--review", type=Path, help="Apply wave review plan JSON with 2x Docker probes")
    parser.add_argument("--group-size", type=int, default=DEFAULT_DISPATCH_GROUP)
    parser.add_argument("--check-overlaps", action="store_true")
    args = parser.parse_args()

    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    lock_path = STAGE_DIR / LOCK_FILE
    with lock_path.open("a+", encoding="utf-8") as lock_f:
        fcntl.flock(lock_f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ov = validate_batch8_control_overlay(base=BASE)
        if args.stage:
            stage_batch9(BASE, STAGE_DIR, overlay=ov)
        result, awaiting, group, all_sft = inspect(
            BASE,
            STAGE_DIR,
            group_size=args.group_size,
            check_overlaps=args.check_overlaps,
            overlay=ov,
        )
        if result["tripped_stop"] in TERMINAL_STOPS:
            _record_tripped_stop(STAGE_DIR, result["tripped_stop"], result)
        print(json.dumps(result, indent=2), flush=True)

        if args.authorize_paid_batch9_group:
            generate(BASE, STAGE_DIR, group, all_sft)
            result, *_ = inspect(BASE, STAGE_DIR, group_size=args.group_size, overlay=ov)
        elif args.authorize_paid_batch9_wave:
            if not group:
                raise ValueError("No authorized Batch 9 work remaining or wave review required")
            target_wave = result["active_wave"]
            while group and result["active_wave"] == target_wave:
                generate(BASE, STAGE_DIR, group, all_sft)
                result, awaiting, group, all_sft = inspect(
                    BASE, STAGE_DIR, group_size=args.group_size, overlay=ov
                )
                if result["tripped_stop"] in TERMINAL_STOPS:
                    _record_tripped_stop(STAGE_DIR, result["tripped_stop"], result)
                (STAGE_DIR / REPORT_FILE).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
                if result["tripped_stop"] in TERMINAL_STOPS or result["stop_reason"] is not None:
                    break
        elif args.review:
            review(STAGE_DIR, awaiting, read(args.review))
            result, *_ = inspect(BASE, STAGE_DIR, group_size=args.group_size, overlay=ov)
        else:
            return

        if result["tripped_stop"] in TERMINAL_STOPS:
            _record_tripped_stop(STAGE_DIR, result["tripped_stop"], result)
        (STAGE_DIR / REPORT_FILE).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
