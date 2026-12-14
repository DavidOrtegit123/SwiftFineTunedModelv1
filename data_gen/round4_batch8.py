"""Batch 8: separately gated dual-track (72 context_unit + 48 algo_unit) Flash run.

Preserves Checkpoint 6, Stage 1 (`checkpoint7_stage1_snapshot/`), and all historical working
copies untouched by isolating Batch 8 state, SFT/RL records, reviews, ledger, and call log
under `data/synth/round4/batch8/`.

Strict bounds:
- Start: $2.053139612 (pinned Stage 1 final ledger)
- Cap:   $2.203139612 (+$0.15 exact, including all verification; no reuse of prior headroom)
- Scope: 10 waves of 12 (C, A, C, A, C, C, A, C, A, C) = 72 context + 48 algorithm attempts
- Model: deepseek-flash only, thinking off, zero repairs, zero retries, no fallback
- Reserve: $0.004 per concurrent root (worst-case 2-call cost $0.00396)
- Baseline: 72 algorithm / 46 context (after Astra's Stage 1 decision `1e0beeb8...`)
- Stops: wave-boundary review gate, >10% R4 duplicates (overall or either track),
  <8% net yield at >=48 attempts per track (<4/48, <5/60, <6/72), 100 eligible cap per
  track (no slot transfer), verification reserve, and sticky terminal stop persistence.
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
from typing import Any

from data_gen.dedup import CorpusDedupIndex, HeldOutDedup, file_sha256
from data_gen.deepseek_client import (
    OFF_PEAK_PRICING_PER_1M,
    BudgetExceededError,
    DeepSeekClient,
    InvalidUsageError,
    estimate_cost_usd,
    is_off_peak_utc,
)
from data_gen.round3_deepseek_synth import FLAGS_SWIFT5
from data_gen.round4_batch5 import IMAGE, append, fingerprint, read
from data_gen.round4_batch6 import BASE
from data_gen.round4_batch7 import (
    BATCH7_QUEUE,
    BUDGET_FILE as B7_BUDGET_FILE,
    CALL_LOG_FILE as B7_CALL_LOG_FILE,
)
from data_gen.round4_batch8_control import (
    STAGE1_FINAL_USD,
    validate_batch7_stage1_decision_overlay,
    verify_checkpoint7_stage1_snapshot,
)
from data_gen.round4_batch8_prep import (
    BATCH8_ALGO_TARGET,
    BATCH8_CONTEXT_TARGET,
    BATCH8_OPERATIONS,
    BATCH8_TOTAL,
    BATCH8_WAVE_SIZE,
    MAX_FRAMED_INPUT_BYTES,
    WAVE_TRACKS,
    build_batch8_items,
    prompt_version_hashes,
)
from data_gen.round4_deepseek_synth import (
    BATCH4_ROOT_RESERVE,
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

STAGE_DIR = BASE / "batch8"
BATCH8_QUEUE = "r4_batch8_queue.jsonl"
STATE_FILE = "r4_batch8_state.jsonl"
SFT_FILE = "r4_batch8_sft.jsonl"
RL_FILE = "r4_batch8_rl.jsonl"
REVIEW_FILE = "r4_batch8_review_queue.jsonl"
MARKER_FILE = "r4_batch8_inflight.json"
STOP_FILE = "r4_batch8_stop.json"
REPORT_FILE = "r4_batch8_report.json"
BUDGET_FILE = "r4_batch8_budget_state.json"
CALL_LOG_FILE = "r4_batch8_call_log.jsonl"
LOCK_FILE = "r4_batch8.lock"

# Pinned digests (verified 100% clean across public/v3/R4-417/pilot/1500-queue/self)
CATALOG_SHA256 = "5e216e0dd5c40c61d1a95f60b0bf44ad606e55a8b15cf815a1be1daeaf4ab1c0"
APPROVED_120_IDS_SHA256 = "d91a90480023d91b5851e24fba4bcd804c2a39c11f9fd854889ab6864d80c3dc"
PINNED_PROMPT_VERSIONS: dict[str, str] = {
    "r4_track_a_system_prompt_sha256": "a9ba3b5123706f2167a0931dc648e916267340dbc6d2276de52ab50652eb8dc4",
    "r4_track_b_system_prompt_sha256": "2e84573516aecfa7fb0b05a0d370ee05077fe5e7477d80842842bad56a15df8e",
    "independent_verifier_system_prompt_sha256": "d68ae26c2a878f2f83df55700a3ddda25faec7c9f264a0ef75af2e4cb006ba1b",
    "batch8_context_contract_sha256": "e75576bb5712f9b8e6298a218844fae4f9837cad2468bfc5128de3265fcf1c16",
    "batch8_algo_contract_sha256": "01eb1162130274a378696d595925c8a99c9ee453c36d1b76b90ec482c27dd0eb",
    "quality_gate_module_sha256": "bff2e8126e3c1ccb780eaf216aaf29921055153ab8c6c20b828b2837be612a8d",
}

START = STAGE1_FINAL_USD  # 2.053139612
INCREMENT_CAP = 0.15
CAP = round(START + INCREMENT_CAP, 9)  # 2.203139612
MAX_ATTEMPTS = BATCH8_TOTAL  # 120
MAX_CONTEXT_ATTEMPTS = BATCH8_CONTEXT_TARGET  # 72
MAX_ALGO_ATTEMPTS = BATCH8_ALGO_TARGET  # 48
WAVE_SIZE = BATCH8_WAVE_SIZE  # 12
DEFAULT_DISPATCH_GROUP = 4
ROOT_RESERVE = BATCH4_ROOT_RESERVE  # 0.004
BASELINE_ALGO = 72
BASELINE_CTX = 46
TRACK_TARGET = 100
EXPECTED_FLASH_OFF_PEAK_RATES = (0.003, 0.15, 0.60)

TERMINAL_STOPS = frozenset({
    "duplicate_limit",
    "duplicate_limit_context",
    "duplicate_limit_algo",
    "yield_limit_context",
    "yield_limit_algo",
    "track_targets_met",
    "exhausted",
    "verification_reserve",
})


def _wave_index(seed_id: str) -> int:
    seq = int(seed_id.rsplit("_", 1)[1])
    if not 1501 <= seq <= 1620:
        raise ValueError(f"Seed ID outside Batch 8 range (001501..001620): {seed_id}")
    return (seq - 1501) // WAVE_SIZE + 1


def _wave_track(wave_idx: int) -> str:
    if not 1 <= wave_idx <= len(WAVE_TRACKS):
        raise ValueError(f"Invalid Batch 8 wave index: {wave_idx}")
    return WAVE_TRACKS[wave_idx - 1]


def verify_flash_rates_and_reserve() -> dict[str, Any]:
    """Verify DeepSeek Flash off-peak rates and prove two worst-case calls fit within $0.004."""
    rates = OFF_PEAK_PRICING_PER_1M.get("deepseek-flash")
    if rates != EXPECTED_FLASH_OFF_PEAK_RATES:
        raise ValueError(
            f"Unexpected deepseek-flash off-peak rates: {rates!r} != {EXPECTED_FLASH_OFF_PEAK_RATES!r}"
        )
    worst_gen = estimate_cost_usd(
        "deepseek-flash", 0, MAX_FRAMED_INPUT_BYTES, 2000, is_off_peak=True
    )
    worst_blind = estimate_cost_usd(
        "deepseek-flash", 0, MAX_FRAMED_INPUT_BYTES, 1600, is_off_peak=True
    )
    worst_two_calls = round(worst_gen + worst_blind, 6)
    if worst_two_calls > ROOT_RESERVE:
        raise ValueError(
            f"Worst-case 2-call cost ${worst_two_calls:.6f} exceeds root reserve ${ROOT_RESERVE:.6f}"
        )
    return {
        "model": "deepseek-flash",
        "off_peak_rates_per_1m": list(rates),
        "max_framed_input_bytes": MAX_FRAMED_INPUT_BYTES,
        "worst_case_two_call_usd": worst_two_calls,
        "root_reserve_usd": ROOT_RESERVE,
    }


def verify_pinned_prompts() -> dict[str, str]:
    """Verify both revised prompts, blind verifier, both contracts, and quality gate match pinned digests."""
    pv = prompt_version_hashes()
    for k, expected in PINNED_PROMPT_VERSIONS.items():
        if pv.get(k) != expected:
            raise ValueError(f"Pinned Batch 8 prompt/gate digest mismatch for {k}: {pv.get(k)} != {expected}")
    return pv


class _Batch8Client(DeepSeekClient):
    """Strict Batch 8 Flash client: 6000-byte framed envelope, no truncation, no retries, fail-closed usage."""

    def chat(self, *, model, messages, max_tokens, role, thinking=False, **kwargs):
        if thinking:
            raise BudgetExceededError("Batch 8 forbids thinking mode")
        size = sum(len(m["content"].encode("utf-8")) + 128 for m in messages)
        if (
            model != "deepseek-flash"
            or size > MAX_FRAMED_INPUT_BYTES
            or max_tokens > {"gen": 2000, "indep_verify": 1600}.get(role, 0)
        ):
            raise BudgetExceededError(
                f"Outside reserved Batch 8 Flash envelope (model={model}, role={role}, "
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
        # Double-check parsed integer usage and positive counts (base client already validated raw usage)
        for field in ("prompt_tokens", "cache_hit_tokens", "cache_miss_tokens", "completion_tokens"):
            val = u.get(field)
            if type(val) is not int or val < 0:
                raise InvalidUsageError(f"Unknown or invalid usage field {field!r}: {val!r}")
        if u["prompt_tokens"] <= 0 or u["completion_tokens"] <= 0:
            raise InvalidUsageError(f"Implausible zero token count in Batch 8 usage: {u!r}")
        if u["cache_hit_tokens"] + u["cache_miss_tokens"] != u["prompt_tokens"]:
            raise InvalidUsageError(f"Inconsistent cache split in Batch 8 usage: {u!r}")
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


def _check_batch8_calls(
    attempts: list[dict[str, Any]],
    calls: list[dict[str, Any]],
    stage1_ledger: dict[str, Any],
    batch8_ledger: dict[str, Any],
) -> None:
    """Reconcile every Batch 8 charge (gen + indep_verify) against Stage 1 and Batch 8 ledger."""
    by_seed = {r["seed_id"]: r for r in attempts}
    roles: set[tuple[str, str]] = set()
    total = stage1_ledger["usd_spent_exact"]
    for c in calls:
        if c.get("status") != "ok" or c.get("attempt") != 1:
            raise ValueError(f"Unresolved, uncertain, or retried Batch 8 call: {c}")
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
            raise ValueError(f"Unexpected or repeated Batch 8 charge: {seed}/{role}")
        roles.add((seed, role))
        for field in ("cache_hit_tokens", "cache_miss_tokens", "completion_tokens"):
            val = c.get(field)
            if type(val) is not int or val < 0:
                raise ValueError(f"Invalid Batch 8 usage field {field} on {seed}/{role}")
        if c["cache_hit_tokens"] + c["cache_miss_tokens"] <= 0 or c["completion_tokens"] <= 0:
            raise ValueError(f"Implausible zero token count in Batch 8 call log for {seed}/{role}")
        cost = estimate_cost_usd(
            c["model"],
            c["cache_hit_tokens"],
            c["cache_miss_tokens"],
            c["completion_tokens"],
            is_off_peak=True,
        )
        if round(cost, 8) != c.get("cost_usd"):
            raise ValueError(f"Batch 8 logged charge differs from token cost for {seed}/{role}")
        total += cost

    for seed, rec in by_seed.items():
        if (seed, "gen") not in roles:
            raise ValueError(f"Missing Batch 8 gen charge for {seed}")
        if rec.get("independently_verified") and (seed, "indep_verify") not in roles:
            raise ValueError(f"Missing Batch 8 indep_verify charge for {seed}")
        if rec.get("repair_attempted") or rec.get("status") == "exception":
            raise ValueError(f"Disallowed repair or exception in Batch 8 state: {seed}")
        if rec.get("indep_status") == "skipped_budget":
            raise ValueError(f"Incomplete blind verification (skipped_budget) for {seed}")

    if batch8_ledger["calls"] != stage1_ledger["calls"] + len(roles) or not math.isclose(
        batch8_ledger["usd_spent_exact"], total, rel_tol=0, abs_tol=1e-10
    ):
        raise ValueError(
            f"Batch 8 ledger differs from Stage 1 + calls: "
            f"ledger={batch8_ledger['usd_spent_exact']} vs expected={total}"
        )
    for k in ("cache_hit_tokens", "cache_miss_tokens", "completion_tokens"):
        if batch8_ledger[k] != stage1_ledger[k] + sum(c[k] for c in calls):
            raise ValueError(f"Batch 8 token count mismatch for {k}")


def stage_batch8(
    base: Path = BASE,
    stage_dir: Path = STAGE_DIR,
    catalog_path: Path = BATCH8_OPERATIONS,
    *,
    overlay: dict[str, Any] | None = None,
) -> Path:
    """Stage separate Batch 8 queue, ledger, and working files without mutating Stage 1 or Checkpoint 6."""
    verify_flash_rates_and_reserve()
    verify_pinned_prompts()
    if not catalog_path.exists() or file_sha256(catalog_path) != CATALOG_SHA256:
        raise ValueError("Batch 8 catalog missing or digest mismatch")
    if overlay is None:
        validate_batch7_stage1_decision_overlay(base=base)
    else:
        verify_checkpoint7_stage1_snapshot(base=base)

    snap6 = base / "checkpoint6_snapshot"
    snap7 = base / "checkpoint7_stage1_snapshot"
    prefix_path = snap7 / BATCH7_QUEUE
    pilot_path = snap6 / "r4_pilot_roots_v1.json"
    _, new_items = build_batch8_items(prefix_path, pilot_path, catalog_path)
    ids_hash = hashlib.sha256(
        ("\n".join(it.seed_id for it in new_items) + "\n").encode("utf-8")
    ).hexdigest()
    if len(new_items) != MAX_ATTEMPTS or ids_hash != APPROVED_120_IDS_SHA256:
        raise ValueError(f"Approved 120-ID list digest mismatch: {ids_hash}")

    expected_queue_bytes = prefix_path.read_bytes() + "".join(
        json.dumps(item.to_dict(), ensure_ascii=False) + "\n" for item in new_items
    ).encode("utf-8")

    stage_dir.mkdir(parents=True, exist_ok=True)
    queue_path = stage_dir / BATCH8_QUEUE
    if not queue_path.exists():
        queue_path.write_bytes(expected_queue_bytes)
    elif queue_path.read_bytes() != expected_queue_bytes:
        raise ValueError("Staged Batch 8 queue differs from pinned 1,500 prefix + 120-root catalog")

    budget_path = stage_dir / BUDGET_FILE
    call_log_path = stage_dir / CALL_LOG_FILE
    if not budget_path.exists():
        budget_path.write_bytes((snap7 / B7_BUDGET_FILE).read_bytes())
    if not call_log_path.exists():
        call_log_path.write_bytes((snap7 / B7_CALL_LOG_FILE).read_bytes())

    for fname in (STATE_FILE, SFT_FILE, RL_FILE, REVIEW_FILE):
        p = stage_dir / fname
        if not p.exists():
            p.write_text("", encoding="utf-8")

    return queue_path


def quality_batch8(
    base_sft: list[dict[str, Any]],
    base_conservative_flags: list[dict[str, Any]],
    b8_sft: list[dict[str, Any]],
    b8_reviews: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], int, int]:
    """Recluster full inventory (417 prior + Batch 8) first, apply all prior blocks + Batch 8 reviews."""
    fresh = {r["id"]: r for r in b8_sft}
    if len(fresh) != len(b8_sft):
        raise ValueError("Duplicate seed IDs in Batch 8 SFT file")
    for r in b8_sft:
        if r.get("batch_id") != 8 or r.get("track") not in ("context_unit", "algo_unit"):
            raise ValueError(f"Unexpected non-Batch-8 row in Batch 8 SFT: {r.get('id')}")

    # Recluster full combined corpus BEFORE validating review bindings and filtering so a blocked
    # sibling can never promote a family and family_id is verified against the reclustered truth.
    combined_sft = list(base_sft) + list(b8_sft)
    families = cluster_candidate_families(combined_sft, strict_lineage=True)
    by_member_fid = {m["id"]: fam["family_id"] for fam in families for m in fam["members"]}

    checked: set[str] = set()
    for rev in b8_reviews:
        key = rev.get("id")
        if (
            not isinstance(key, str)
            or key in checked
            or key not in fresh
            or rev.get("source_sha256") != fingerprint(fresh[key])
        ):
            raise ValueError(f"Unmatched, stale, or repeated Batch 8 review: {key!r}")
        row = fresh[key]
        if rev.get("track") != row.get("track"):
            raise ValueError(
                f"Track mismatch in Batch 8 review for {key}: {rev.get('track')!r} != {row.get('track')!r}"
            )
        if rev.get("family_id") != row.get("family_id") or rev.get("family_id") != by_member_fid[key]:
            raise ValueError(
                f"Family ID mismatch in Batch 8 review for {key}: "
                f"review={rev.get('family_id')!r}, row={row.get('family_id')!r}, reclustered={by_member_fid[key]!r}"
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
            raise ValueError(f"Unknown Batch 8 review decision {dec!r} for {key}")
        checked.add(key)

    decision_by_id = {r["id"]: r["decision"] for r in b8_reviews}
    accepted = {k for k, d in decision_by_id.items() if d == "accept"}

    b8_blocked = [
        {
            "id": k,
            "family_id": by_member_fid[k],
            "decision": decision_by_id[k] if k in checked else "quarantine",
        }
        for k in fresh
        if k not in accepted
    ]
    all_flags = list(base_conservative_flags) + b8_blocked
    _, summary = review_families(families, all_flags)

    net_new_algo = summary["eligible"]["algo_unit"] - BASELINE_ALGO
    net_new_ctx = summary["eligible"]["context_unit"] - BASELINE_CTX
    if net_new_algo < 0:
        raise ValueError(
            f"Algorithm eligible count regressed below baseline {BASELINE_ALGO}: "
            f"{summary['eligible']['algo_unit']}"
        )
    if net_new_ctx < 0:
        raise ValueError(
            f"Context eligible count regressed below baseline {BASELINE_CTX}: "
            f"{summary['eligible']['context_unit']}"
        )

    awaiting = {k: fresh[k] for k in sorted(fresh.keys() - checked)}
    return summary, awaiting, net_new_ctx, net_new_algo


def compute_dispatch_and_stop(
    *,
    spent: float,
    ctx_attempted: int,
    algo_attempted: int,
    ctx_duplicates: int,
    algo_duplicates: int,
    net_new_ctx: int,
    net_new_algo: int,
    active_wave_pending_count: int,
    remaining_dispatchable_count: int,
    awaiting_prior_wave: bool,
    awaiting_any: bool,
    tripped_stop: str | None = None,
    group_size: int = DEFAULT_DISPATCH_GROUP,
) -> tuple[int, str | None, str | None]:
    """Compute (next_dispatch_size, stop_reason, terminal_stop) respecting all Batch 8 dual-track rules."""
    if not START <= round(spent, 9) <= CAP:
        raise ValueError(f"Batch 8 cumulative spend ${spent:.9f} outside [{START}, {CAP}]")
    if not 0 <= ctx_attempted <= MAX_CONTEXT_ATTEMPTS:
        raise ValueError(f"Invalid context attempts: {ctx_attempted}")
    if not 0 <= algo_attempted <= MAX_ALGO_ATTEMPTS:
        raise ValueError(f"Invalid algorithm attempts: {algo_attempted}")
    if group_size < 1 or group_size > WAVE_SIZE:
        raise ValueError(f"Invalid dispatch group_size: {group_size}")

    attempted = ctx_attempted + algo_attempted
    duplicates = ctx_duplicates + algo_duplicates
    affordable = int((CAP - spent + 1e-12) / ROOT_RESERVE)
    at_wave_boundary = attempted > 0 and attempted % WAVE_SIZE == 0

    ctx_elig = BASELINE_CTX + net_new_ctx
    algo_elig = BASELINE_ALGO + net_new_algo
    both_targets_met = ctx_elig >= TRACK_TARGET and algo_elig >= TRACK_TARGET

    computed_terminal: str | None = None
    if at_wave_boundary and not awaiting_any:
        if duplicates * 10 > attempted:
            computed_terminal = "duplicate_limit"
        elif ctx_attempted > 0 and ctx_duplicates * 10 > ctx_attempted:
            computed_terminal = "duplicate_limit_context"
        elif algo_attempted > 0 and algo_duplicates * 10 > algo_attempted:
            computed_terminal = "duplicate_limit_algo"
        elif ctx_attempted >= 48 and ctx_attempted % WAVE_SIZE == 0 and net_new_ctx * 100 < 8 * ctx_attempted:
            computed_terminal = "yield_limit_context"
        elif algo_attempted >= 48 and algo_attempted % WAVE_SIZE == 0 and net_new_algo * 100 < 8 * algo_attempted:
            computed_terminal = "yield_limit_algo"

    if computed_terminal is None and not awaiting_any:
        if both_targets_met:
            computed_terminal = "track_targets_met"
        elif remaining_dispatchable_count == 0:
            computed_terminal = "exhausted"
        elif affordable == 0:
            computed_terminal = "verification_reserve"

    effective_terminal = tripped_stop or computed_terminal
    if effective_terminal is not None:
        return 0, effective_terminal, effective_terminal

    if awaiting_prior_wave or (remaining_dispatchable_count == 0 and awaiting_any):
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
        raise ValueError(f"Corrupt Batch 8 stop record: {reason!r}")
    return reason


def _record_tripped_stop(stage_dir: Path, reason: str, report: dict[str, Any]) -> None:
    stop_path = stage_dir / STOP_FILE
    if stop_path.exists():
        existing = read(stop_path)
        if existing.get("stop_reason") not in TERMINAL_STOPS:
            raise ValueError("Corrupt existing Batch 8 stop record")
        return
    payload = {
        "stop_reason": reason,
        "attempted": report["attempted"],
        "remaining": report["remaining"],
        "by_track": report["by_track"],
        "duplicates": report["duplicates"],
        "duplicate_rate": report["duplicate_rate"],
        "cumulative_usd": report["cumulative_usd"],
        "ceiling_usd": CAP,
        "reviewed_inventory": report["reviewed_inventory"],
    }
    stop_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def inspect(
    base: Path = BASE,
    stage_dir: Path = STAGE_DIR,
    *,
    catalog_path: Path = BATCH8_OPERATIONS,
    group_size: int = DEFAULT_DISPATCH_GROUP,
    check_overlaps: bool = False,
    overlay: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], list[Any], list[dict[str, Any]]]:
    """Verify full Batch 8 integrity, reconcile cumulative ledger & reviews, compute next dispatch group."""
    rate_info = verify_flash_rates_and_reserve()
    prompt_info = verify_pinned_prompts()
    if not catalog_path.exists() or file_sha256(catalog_path) != CATALOG_SHA256:
        raise ValueError("Batch 8 catalog missing or digest mismatch")
    if (stage_dir / MARKER_FILE).exists():
        raise ValueError("Unresolved in-flight Batch 8 group. Reconcile manually before restart.")

    ov = overlay if overlay is not None else validate_batch7_stage1_decision_overlay(base=base)
    snap6 = base / "checkpoint6_snapshot"
    snap7 = base / "checkpoint7_stage1_snapshot"
    queue_path = stage_dir / BATCH8_QUEUE
    if not queue_path.exists():
        raise ValueError("Batch 8 queue not staged yet. Run with --stage first.")

    prefix_path = snap7 / BATCH7_QUEUE
    pilot_path = snap6 / "r4_pilot_roots_v1.json"
    _, new_items = build_batch8_items(prefix_path, pilot_path, catalog_path)
    expected_queue_bytes = prefix_path.read_bytes() + "".join(
        json.dumps(item.to_dict(), ensure_ascii=False) + "\n" for item in new_items
    ).encode("utf-8")
    if queue_path.read_bytes() != expected_queue_bytes:
        raise ValueError("Staged Batch 8 queue modified or differs from pinned catalog")

    eligible_120_ids = [it.seed_id for it in new_items]
    ids_hash = hashlib.sha256(("\n".join(eligible_120_ids) + "\n").encode("utf-8")).hexdigest()
    if len(eligible_120_ids) != MAX_ATTEMPTS or ids_hash != APPROVED_120_IDS_SHA256:
        raise ValueError("Approved 120-ID list digest mismatch")

    attempts = _read_jsonl(stage_dir / STATE_FILE)
    b8_sft = _read_jsonl(stage_dir / SFT_FILE)
    b8_rl = _read_jsonl(stage_dir / RL_FILE)
    b8_reviews = _read_jsonl(stage_dir / REVIEW_FILE)

    attempted_ids = [r["seed_id"] for r in attempts]
    if len(attempted_ids) != len(set(attempted_ids)):
        raise ValueError("Duplicate seed_id in Batch 8 state (replay detected)")
    if len(attempts) > MAX_ATTEMPTS or not set(attempted_ids).issubset(set(eligible_120_ids)):
        raise ValueError("Unexpected seed_id in Batch 8 state")

    pass_ids = {r["seed_id"] for r in attempts if r["status"] == "pass"}
    if {r["id"] for r in b8_sft} != pass_ids or {r["id"] for r in b8_rl} != pass_ids:
        raise ValueError("Batch 8 SFT/RL records do not match passing state rows")

    combined_pairs = {
        "sft": ov["pairs"]["sft"] + b8_sft,
        "rl": ov["pairs"]["rl"] + b8_rl,
        "repairs": ov["pairs"]["repairs"],
    }
    check_pairs(**combined_pairs)
    if check_overlaps:
        _audit_overlaps(combined_pairs["sft"])

    # Load pending Batch 8 items
    history = _read_jsonl(queue_path)
    excluded_ids = {r["seed_id"] for r in history[:1500]} | set(attempted_ids)
    pending = load_pending_queue_items(
        queue_path,
        attempted_seed_ids=excluded_ids,
        pilot_roots_path=pilot_path,
    )
    if (
        len(pending) + len(attempts) != MAX_ATTEMPTS
        or any(
            it.batch_id != 8 or it.track not in ("context_unit", "algo_unit") or it.model != "deepseek-flash"
            for it in pending
        )
    ):
        raise ValueError("Unexpected pending Batch 8 operation list")

    # Reconcile cumulative ledger and call log strictly against Stage 1
    stage1_ledger = read(snap7 / B7_BUDGET_FILE)
    batch8_ledger = read(stage_dir / BUDGET_FILE)
    old_call_bytes = (snap7 / B7_CALL_LOG_FILE).read_bytes()
    new_call_bytes = (stage_dir / CALL_LOG_FILE).read_bytes()
    if not new_call_bytes.startswith(old_call_bytes):
        raise ValueError("Batch 8 call log prefix differs from Stage 1 snapshot")
    if round(stage1_ledger["usd_spent_exact"], 9) != START:
        raise ValueError(f"Stage 1 ledger start mismatch: {stage1_ledger['usd_spent_exact']}")
    offset = len(old_call_bytes.splitlines())
    calls = _read_jsonl(stage_dir / CALL_LOG_FILE)[offset:]
    _check_batch8_calls(attempts, calls, stage1_ledger, batch8_ledger)

    # Recluster full inventory and apply all prior conservative blocks + Batch 8 reviews
    summary, awaiting, net_new_ctx, net_new_algo = quality_batch8(
        ov["pairs"]["sft"],
        ov["all_conservative_flags"],
        b8_sft,
        b8_reviews,
    )

    spent = batch8_ledger["usd_spent_exact"]
    ctx_attempts = [r for r in attempts if r["track"] == "context_unit"]
    algo_attempts = [r for r in attempts if r["track"] == "algo_unit"]
    ctx_dups = sum(r["status"] == "dedup_dropped_r4_dup" for r in ctx_attempts)
    algo_dups = sum(r["status"] == "dedup_dropped_r4_dup" for r in algo_attempts)
    duplicates = ctx_dups + algo_dups
    tripped_stop = _read_tripped_stop(stage_dir)

    # Filter out tracks that already reached 100 eligible families (never transfer unused slots!)
    ctx_done = summary["eligible"]["context_unit"] >= TRACK_TARGET or len(ctx_attempts) >= MAX_CONTEXT_ATTEMPTS
    algo_done = summary["eligible"]["algo_unit"] >= TRACK_TARGET or len(algo_attempts) >= MAX_ALGO_ATTEMPTS
    dispatchable_pending = [
        it
        for it in pending
        if (it.track == "context_unit" and not ctx_done)
        or (it.track == "algo_unit" and not algo_done)
    ]

    if dispatchable_pending:
        active_wave = _wave_index(dispatchable_pending[0].seed_id)
        active_wave_track = _wave_track(active_wave)
        wave_pending = [it for it in dispatchable_pending if _wave_index(it.seed_id) == active_wave]
        awaiting_prior_wave = any(_wave_index(sid) < active_wave for sid in awaiting)
    else:
        active_wave = None
        active_wave_track = None
        wave_pending = []
        awaiting_prior_wave = bool(awaiting)

    n, stop_reason, effective_terminal = compute_dispatch_and_stop(
        spent=spent,
        ctx_attempted=len(ctx_attempts),
        algo_attempted=len(algo_attempts),
        ctx_duplicates=ctx_dups,
        algo_duplicates=algo_dups,
        net_new_ctx=net_new_ctx,
        net_new_algo=net_new_algo,
        active_wave_pending_count=len(wave_pending),
        remaining_dispatchable_count=len(dispatchable_pending),
        awaiting_prior_wave=awaiting_prior_wave,
        awaiting_any=bool(awaiting),
        tripped_stop=tripped_stop,
        group_size=group_size,
    )

    gate_counts = Counter(r.get("quality_gate_status", "not_run") for r in attempts)
    ctx_reviews = [r for r in b8_reviews if _wave_track(_wave_index(r["id"])) == "context_unit"]
    algo_reviews = [r for r in b8_reviews if _wave_track(_wave_index(r["id"])) == "algo_unit"]

    report = {
        "batch_id": 8,
        "stage": "dual_track_batch8",
        "catalog_sha256": CATALOG_SHA256,
        "approved_120_ids_sha256": APPROVED_120_IDS_SHA256,
        "prompt_versions": prompt_info,
        "rates": rate_info,
        "attempted": len(attempts),
        "remaining": len(pending),
        "remaining_dispatchable": len(dispatchable_pending),
        "active_wave": active_wave,
        "active_wave_track": active_wave_track,
        "wave_pending": len(wave_pending),
        "dispatch_group_size": group_size,
        "next_dispatch": n,
        "statuses": dict(Counter(r["status"] for r in attempts)),
        "quality_gate_statuses": dict(gate_counts),
        "calls": dict(Counter(c["role"] for c in calls)),
        "duplicates": duplicates,
        "duplicate_rate": round(duplicates / max(len(attempts), 1), 6),
        "by_track": {
            "context_unit": {
                "attempted": len(ctx_attempts),
                "limit": MAX_CONTEXT_ATTEMPTS,
                "duplicates": ctx_dups,
                "duplicate_rate": round(ctx_dups / max(len(ctx_attempts), 1), 6),
                "blind_passes": sum(bool(r.get("independently_verified")) for r in ctx_attempts),
                "reviewed_accepts": sum(r["decision"] == "accept" for r in ctx_reviews),
                "reviewed_excludes": sum(r["decision"] == "exclude" for r in ctx_reviews),
                "reviewed_quarantines": sum(r["decision"] == "quarantine" for r in ctx_reviews),
                "net_new_families": net_new_ctx,
                "reviewed_net_yield": round(net_new_ctx / max(len(ctx_attempts), 1), 6),
            },
            "algo_unit": {
                "attempted": len(algo_attempts),
                "limit": MAX_ALGO_ATTEMPTS,
                "duplicates": algo_dups,
                "duplicate_rate": round(algo_dups / max(len(algo_attempts), 1), 6),
                "blind_passes": sum(bool(r.get("independently_verified")) for r in algo_attempts),
                "reviewed_accepts": sum(r["decision"] == "accept" for r in algo_reviews),
                "reviewed_excludes": sum(r["decision"] == "exclude" for r in algo_reviews),
                "reviewed_quarantines": sum(r["decision"] == "quarantine" for r in algo_reviews),
                "net_new_families": net_new_algo,
                "reviewed_net_yield": round(net_new_algo / max(len(algo_attempts), 1), 6),
            },
        },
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
) -> None:
    """Execute one authorized Flash-only Batch 8 dispatch group with revised prompts + quality gate."""
    if not group:
        raise ValueError("No authorized Batch 8 dispatch remaining or wave review required")
    verify_flash_rates_and_reserve()
    verify_pinned_prompts()
    if any(
        item.batch_id != 8
        or item.track not in ("context_unit", "algo_unit")
        or item.model != "deepseek-flash"
        for item in group
    ):
        raise ValueError("Invalid item in Batch 8 dispatch")

    safe, reason = is_off_peak_utc()
    if not safe:
        raise ValueError(reason)
    version = swift_version(image=IMAGE, backend="docker")
    if "Swift version 6.4" not in version:
        raise ValueError(version)

    # Dedup against public eval, full v3, and ALL Round 4 SFT rows (including blocked rows!)
    public, prior, current = HeldOutDedup(), load_prior_v3_index(), CorpusDedupIndex()
    for row in all_sft_rows:
        current.add_record(row, label=row["id"])

    client = _Batch8Client(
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
        raise ValueError("Insufficient available USD balance for Batch 8")
    client.check_gates(additional_reserve_usd=len(group) * ROOT_RESERVE)
    print(
        f"{version} | {reason} | funds verified | dispatching {len(group)} {group[0].track} roots "
        f"({group[0].seed_id}..{group[-1].seed_id})",
        flush=True,
    )

    lock = threading.Lock()
    with CompilePool(workers=min(4, len(group)), image=IMAGE) as pool, ThreadPoolExecutor(
        max_workers=len(group)
    ) as executor:
        with (stage_dir / MARKER_FILE).open("x", encoding="utf-8") as f:
            json.dump([item.seed_id for item in group], f)
        futures = [
            executor.submit(
                process_one_r4_queue_item,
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
    (stage_dir / MARKER_FILE).rename(stage_dir / f"r4_batch8_group_{group[0].seed_id}.json")


def _run_probe_twice(pool: CompilePool, context: str, solution: str, probe: str) -> tuple[str, list[str], str]:
    """Compile and run a fresh boundary probe twice in isolated Docker Swift 5 -Onone, capturing stdout."""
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
) -> None:
    """Run two isolated Docker Swift 5 -Onone boundary probes per awaiting candidate. Never alter source tests."""
    if not awaiting or set(plan) != set(awaiting):
        raise ValueError(
            f"Supply one disposition for every awaiting Batch 8 row: expected {sorted(awaiting)}"
        )
    with CompilePool(workers=2, image=IMAGE) as pool:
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
                status, observed_stdout, diag = _run_probe_twice(
                    pool, row.get("context", ""), extract_code(row["assistant"]), probe
                )
                if "compile_error" in status:
                    raise ValueError(f"Check diagnostic syntax for {key}: {diag[:300]}")
                runs = 2
                if expected_stdout is not None and any(s != expected_stdout for s in observed_stdout):
                    status = "stdout_mismatch"

            if requested_decision == "accept":
                if not (status == "pass" and runs == 2 and probe and row.get("independently_verified")):
                    raise ValueError(
                        f"Cannot accept {key}: status={status}, runs={runs}, "
                        f"indep={row.get('independently_verified')}, stdout={observed_stdout!r}"
                    )
                final_decision = "accept"
            else:
                final_decision = requested_decision

            append(
                stage_dir / REVIEW_FILE,
                {
                    "id": key,
                    "track": row["track"],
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
            print(key, row["track"], status, final_decision, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Round 4 §2 Batch 8 dual-track launcher")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--stage", action="store_true", help="Stage separate Batch 8 queue and ledger")
    mode.add_argument("--authorize-paid-batch8-group", action="store_true", help="Dispatch next group")
    mode.add_argument(
        "--authorize-paid-batch8-wave",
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
        ov = validate_batch7_stage1_decision_overlay(base=BASE)
        if args.stage:
            stage_batch8(BASE, STAGE_DIR, overlay=ov)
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

        if args.authorize_paid_batch8_group:
            generate(BASE, STAGE_DIR, group, all_sft)
            result, *_ = inspect(BASE, STAGE_DIR, group_size=args.group_size, overlay=ov)
        elif args.authorize_paid_batch8_wave:
            if not group:
                raise ValueError("No authorized Batch 8 work remaining or wave review required")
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
