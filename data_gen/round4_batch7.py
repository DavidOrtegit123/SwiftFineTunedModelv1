"""Batch 7 Stage 1: separately gated 60-attempt context_unit Flash diagnostic pilot.

Preserves Checkpoint 6 and all historical working copies untouched by isolating Stage 1
state, SFT/RL records, reviews, ledger, and call log under `data/synth/round4/batch7_stage1/`.
Reconciles cumulative spend strictly from Checkpoint 6 ($2.006591012) to the Stage 1 cap
($2.056591012, +$0.05 exact), separates dispatch group size from 12-root statistical waves,
requires both revised Round 4 prompts and the offline quality gate, enforces wave-boundary
review and cumulative duplicate (>10%) / yield (<8% at 48 and 60) / reserve stops.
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
    estimate_cost_usd,
    is_off_peak_utc,
)
from data_gen.round4_batch5 import IMAGE, append, fingerprint, read
from data_gen.round4_batch6 import (
    BASE,
    BATCH6_QUEUE,
    STOP_FILE as BATCH6_STOP_FILE,
)
from data_gen.round4_batch7_prep import (
    BATCH7_CONTRACT,
    BATCH7_OPERATIONS,
    BATCH7_TOTAL,
    BATCH7_WAVE_SIZE,
    MAX_FRAMED_INPUT_BYTES,
    build_batch7_items,
    prompt_version_hashes,
)
from data_gen.round4_checkpoint6_review import verify_checkpoint6_snapshot
from data_gen.round4_deepseek_synth import (
    BATCH4_ROOT_RESERVE,
    load_prior_v3_index,
    process_one_r4_queue_item,
    verify_in_docker_deterministic,
)
from data_gen.round4_hardening import (
    HARDENING_DECISION_FILE,
    HARDENING_DIR,
    validate_hardening_decision_overlay,
)
from data_gen.round4_lineage import _audit_overlaps, _read_jsonl
from data_gen.round4_quality import check_pairs, review_families
from data_gen.round4_queue import load_pending_queue_items
from data_gen.round4_split import cluster_candidate_families
from eval.benchmarks import extract_code
from eval.sandbox import CompilePool, swift_version

STAGE_DIR = BASE / "batch7_stage1"
BATCH7_QUEUE = "r4_batch7_queue.jsonl"
STATE_FILE = "r4_batch7_state.jsonl"
SFT_FILE = "r4_batch7_sft.jsonl"
RL_FILE = "r4_batch7_rl.jsonl"
REVIEW_FILE = "r4_batch7_review_queue.jsonl"
MARKER_FILE = "r4_batch7_inflight.json"
STOP_FILE = "r4_batch7_stop.json"
REPORT_FILE = "r4_batch7_report.json"
BUDGET_FILE = "r4_batch7_budget_state.json"
CALL_LOG_FILE = "r4_batch7_call_log.jsonl"
LOCK_FILE = "r4_batch7.lock"

CATALOG_SHA256 = "a7ed6b9735b7783d28b17432cdb546eac3b3a1e5a55d602109130da2b9f158c6"
APPROVED_60_IDS_SHA256 = "6c5a813727318b677ee0442a23ecbcd9f83a87ed2053d13e122240914cf18c1b"
R4_TRACK_A_PROMPT_SHA256 = "a9ba3b5123706f2167a0931dc648e916267340dbc6d2276de52ab50652eb8dc4"
INDEP_VERIFIER_PROMPT_SHA256 = "d68ae26c2a878f2f83df55700a3ddda25faec7c9f264a0ef75af2e4cb006ba1b"
BATCH7_CONTRACT_SHA256 = "b48f3d05162c2ebbcd7e3f7d60b31c6618ac9a6614e591aceda558d6980b7098"

START = 2.006591012
CAP = 2.056591012
MAX_ATTEMPTS = BATCH7_TOTAL  # 60
WAVE_SIZE = BATCH7_WAVE_SIZE  # 12
DEFAULT_DISPATCH_GROUP = 4
ROOT_RESERVE = BATCH4_ROOT_RESERVE  # 0.004
BASELINE_ALGO = 72
BASELINE_CTX = 37
EXPECTED_FLASH_OFF_PEAK_RATES = (0.003, 0.15, 0.60)
TERMINAL_STOPS = frozenset({"duplicate_limit", "yield_limit", "exhausted", "verification_reserve"})


def _wave_index(seed_id: str) -> int:
    seq = int(seed_id.rsplit("_", 1)[1])
    if not 1441 <= seq <= 1500:
        raise ValueError(f"Seed ID outside Batch 7 range (001441..001500): {seed_id}")
    return (seq - 1441) // WAVE_SIZE + 1


def verify_flash_rates_and_reserve() -> dict[str, Any]:
    """Verify DeepSeek Flash off-peak rates and prove two worst-case calls fit within $0.004."""
    rates = OFF_PEAK_PRICING_PER_1M.get("deepseek-flash")
    if rates != EXPECTED_FLASH_OFF_PEAK_RATES:
        raise ValueError(
            f"Unexpected deepseek-flash off-peak rates: {rates!r} != {EXPECTED_FLASH_OFF_PEAK_RATES!r}"
        )
    # Worst-case bound: 6000 bytes -> <= 6000 cache-miss input tokens per call; 2000 gen + 1600 blind output.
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
    """Verify revised Track A prompt, blind verifier prompt, and Batch 7 contract match pinned digests."""
    pv = prompt_version_hashes()
    if (
        pv["r4_track_a_system_prompt_sha256"] != R4_TRACK_A_PROMPT_SHA256
        or pv["independent_verifier_system_prompt_sha256"] != INDEP_VERIFIER_PROMPT_SHA256
        or pv["batch7_contract_sha256"] != BATCH7_CONTRACT_SHA256
    ):
        raise ValueError(f"Pinned Batch 7 prompt version mismatch: {pv}")
    return pv


class _Batch7Client(DeepSeekClient):
    """Strict Stage 1 Flash client: 6000-byte framed envelope, no truncation, no retries, fail-closed usage."""

    def chat(self, *, model, messages, max_tokens, role, thinking=False, **kwargs):
        if thinking:
            raise BudgetExceededError("Stage 1 forbids thinking mode")
        size = sum(len(m["content"].encode("utf-8")) + 128 for m in messages)
        if (
            model != "deepseek-flash"
            or size > MAX_FRAMED_INPUT_BYTES
            or max_tokens > {"gen": 2000, "indep_verify": 1600}.get(role, 0)
        ):
            raise BudgetExceededError(
                f"Outside reserved Stage 1 Flash envelope (model={model}, role={role}, "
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
        # Fail closed on missing, non-integer, or inconsistent usage / charges.
        for field in ("cache_hit_tokens", "cache_miss_tokens", "completion_tokens"):
            val = u.get(field)
            if not isinstance(val, int) or isinstance(val, bool) or val < 0:
                raise RuntimeError(f"Unknown or invalid usage field {field!r}: {val!r}")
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
            or not math.isfinite(actual_cost)
            or actual_cost < 0
            or not math.isclose(float(actual_cost), expected_cost, rel_tol=0, abs_tol=1e-9)
        ):
            raise RuntimeError(
                f"Charge mismatch or unknown cost: reported={actual_cost!r} expected={expected_cost!r}"
            )
        return reply, u


def _check_batch7_calls(
    attempts: list[dict[str, Any]],
    calls: list[dict[str, Any]],
    checkpoint_ledger: dict[str, Any],
    stage_ledger: dict[str, Any],
) -> None:
    """Reconcile every Stage 1 charge (gen + indep_verify) against Checkpoint 6 and Stage 1 ledger."""
    by_seed = {r["seed_id"]: r for r in attempts}
    roles: set[tuple[str, str]] = set()
    total = checkpoint_ledger["usd_spent_exact"]
    for c in calls:
        if c.get("status") != "ok" or c.get("attempt") != 1:
            raise ValueError(f"Unresolved or retried Batch 7 call: {c}")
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
            raise ValueError(f"Unexpected or repeated Batch 7 charge: {seed}/{role}")
        roles.add((seed, role))
        for field in ("cache_hit_tokens", "cache_miss_tokens", "completion_tokens"):
            val = c.get(field)
            if not isinstance(val, int) or isinstance(val, bool) or val < 0:
                raise ValueError(f"Invalid Batch 7 usage field {field} on {seed}/{role}")
        cost = estimate_cost_usd(
            c["model"],
            c["cache_hit_tokens"],
            c["cache_miss_tokens"],
            c["completion_tokens"],
            is_off_peak=True,
        )
        if round(cost, 8) != c.get("cost_usd"):
            raise ValueError(f"Batch 7 logged charge differs from token cost for {seed}/{role}")
        total += cost

    for seed, rec in by_seed.items():
        if (seed, "gen") not in roles:
            raise ValueError(f"Missing Batch 7 gen charge for {seed}")
        if rec.get("independently_verified") and (seed, "indep_verify") not in roles:
            raise ValueError(f"Missing Batch 7 indep_verify charge for {seed}")
        if rec.get("repair_attempted") or rec.get("status") == "exception":
            raise ValueError(f"Disallowed repair or exception in Batch 7 state: {seed}")
        if rec.get("indep_status") == "skipped_budget":
            raise ValueError(f"Incomplete blind verification (skipped_budget) for {seed}")

    if stage_ledger["calls"] != checkpoint_ledger["calls"] + len(roles) or not math.isclose(
        stage_ledger["usd_spent_exact"], total, rel_tol=0, abs_tol=1e-10
    ):
        raise ValueError(
            f"Batch 7 ledger differs from Checkpoint 6 + calls: "
            f"ledger={stage_ledger['usd_spent_exact']} vs expected={total}"
        )
    for k in ("cache_hit_tokens", "cache_miss_tokens", "completion_tokens"):
        if stage_ledger[k] != checkpoint_ledger[k] + sum(c[k] for c in calls):
            raise ValueError(f"Batch 7 token count mismatch for {k}")


def stage_batch7(
    base: Path = BASE,
    stage_dir: Path = STAGE_DIR,
    catalog_path: Path = BATCH7_OPERATIONS,
    *,
    overlay: dict[str, Any] | None = None,
) -> Path:
    """Stage separate Batch 7 queue, ledger, and working files without mutating Checkpoint 6."""
    verify_flash_rates_and_reserve()
    verify_pinned_prompts()
    if not catalog_path.exists() or file_sha256(catalog_path) != CATALOG_SHA256:
        raise ValueError("Batch 7 catalog missing or digest mismatch")
    verify_checkpoint6_snapshot(base)
    if overlay is None:
        validate_hardening_decision_overlay(base=base)

    # Verify Batch 6 terminal stop is preserved
    b6_stop = base / BATCH6_STOP_FILE
    if not b6_stop.exists() or read(b6_stop).get("stop_reason") != "track_targets_met":
        raise ValueError("Batch 6 terminal stop (track_targets_met) missing or altered")

    snap6 = base / "checkpoint6_snapshot"
    prefix_path = snap6 / BATCH6_QUEUE
    pilot_path = snap6 / "r4_pilot_roots_v1.json"
    _, new_items = build_batch7_items(prefix_path, pilot_path, catalog_path)
    ids_hash = hashlib.sha256(
        ("\n".join(it.seed_id for it in new_items) + "\n").encode("utf-8")
    ).hexdigest()
    if len(new_items) != MAX_ATTEMPTS or ids_hash != APPROVED_60_IDS_SHA256:
        raise ValueError(f"Approved 60-ID list digest mismatch: {ids_hash}")

    expected_queue_bytes = prefix_path.read_bytes() + "".join(
        json.dumps(item.to_dict(), ensure_ascii=False) + "\n" for item in new_items
    ).encode("utf-8")

    stage_dir.mkdir(parents=True, exist_ok=True)
    queue_path = stage_dir / BATCH7_QUEUE
    if not queue_path.exists():
        queue_path.write_bytes(expected_queue_bytes)
    elif queue_path.read_bytes() != expected_queue_bytes:
        raise ValueError("Staged Batch 7 queue differs from pinned 1,440 prefix + 60-root catalog")

    budget_path = stage_dir / BUDGET_FILE
    call_log_path = stage_dir / CALL_LOG_FILE
    if not budget_path.exists():
        budget_path.write_bytes((snap6 / "r4_budget_state.json").read_bytes())
    if not call_log_path.exists():
        call_log_path.write_bytes((snap6 / "r4_call_log.jsonl").read_bytes())

    for fname in (STATE_FILE, SFT_FILE, RL_FILE, REVIEW_FILE):
        p = stage_dir / fname
        if not p.exists():
            p.write_text("", encoding="utf-8")

    return queue_path


def quality_batch7(
    base_sft: list[dict[str, Any]],
    base_conservative_flags: list[dict[str, Any]],
    b7_sft: list[dict[str, Any]],
    b7_reviews: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], int]:
    """Recluster full inventory (Checkpoint 6 + Batch 7) first, apply all prior blocks + Batch 7 reviews."""
    fresh = {r["id"]: r for r in b7_sft}
    if len(fresh) != len(b7_sft):
        raise ValueError("Duplicate seed IDs in Batch 7 SFT file")
    for r in b7_sft:
        if r.get("batch_id") != 7 or r.get("track") != "context_unit":
            raise ValueError(f"Unexpected non-Batch-7 or non-context row in Batch 7 SFT: {r.get('id')}")

    checked: set[str] = set()
    for rev in b7_reviews:
        key = rev["id"]
        if key in checked or key not in fresh or rev["source_sha256"] != fingerprint(fresh[key]):
            raise ValueError(f"Unmatched, stale, or repeated Batch 7 review: {key}")
        dec = rev["decision"]
        if dec == "accept":
            if (
                not fresh[key].get("independently_verified")
                or rev.get("status") != "pass"
                or not rev.get("probe")
                or rev.get("runs") != 2
            ):
                raise ValueError(f"Missing blind or 2x boundary verification for accepted {key}")
        elif dec not in ("exclude", "quarantine"):
            raise ValueError(f"Unknown Batch 7 review decision {dec!r} for {key}")
        checked.add(key)

    decision_by_id = {r["id"]: r["decision"] for r in b7_reviews}
    accepted = {k for k, d in decision_by_id.items() if d == "accept"}

    # Cluster full combined corpus BEFORE filtering so a blocked sibling can never promote a family.
    combined_sft = list(base_sft) + list(b7_sft)
    families = cluster_candidate_families(combined_sft, strict_lineage=True)
    by_member_fid = {m["id"]: fam["family_id"] for fam in families for m in fam["members"]}

    b7_blocked = [
        {
            "id": k,
            "family_id": by_member_fid[k],
            "decision": decision_by_id[k] if k in checked else "quarantine",
        }
        for k in fresh
        if k not in accepted
    ]
    all_flags = list(base_conservative_flags) + b7_blocked
    _, summary = review_families(families, all_flags)

    if summary["eligible"]["algo_unit"] != BASELINE_ALGO:
        raise ValueError(
            f"Algorithm baseline violated: {summary['eligible']['algo_unit']} != {BASELINE_ALGO}"
        )
    net_new_ctx = summary["eligible"]["context_unit"] - BASELINE_CTX
    if net_new_ctx < 0:
        raise ValueError(f"Context eligible count regressed below {BASELINE_CTX}: {summary['eligible']['context_unit']}")

    awaiting = {k: fresh[k] for k in sorted(fresh.keys() - checked)}
    return summary, awaiting, net_new_ctx


def compute_dispatch_and_stop(
    *,
    spent: float,
    attempted: int,
    pending_count: int,
    wave_pending_count: int,
    duplicates: int,
    net_new_ctx: int,
    awaiting_prior_wave: bool,
    awaiting_any: bool,
    tripped_stop: str | None = None,
    group_size: int = DEFAULT_DISPATCH_GROUP,
) -> tuple[int, str | None, str | None]:
    """Compute (next_dispatch_size, stop_reason, terminal_stop) respecting all Stage 1 rules."""
    if not START <= round(spent, 9) <= CAP:
        raise ValueError(f"Batch 7 cumulative spend ${spent:.9f} outside [{START}, {CAP}]")
    if not 0 <= attempted <= MAX_ATTEMPTS or attempted + pending_count != MAX_ATTEMPTS:
        raise ValueError(f"Batch 7 attempt/pending counts invalid: {attempted}/{pending_count}")
    if not 0 <= wave_pending_count <= pending_count:
        raise ValueError("Batch 7 wave_pending_count outside bounds")
    if group_size < 1 or group_size > WAVE_SIZE:
        raise ValueError(f"Invalid dispatch group_size: {group_size}")

    affordable = int((CAP - spent + 1e-12) / ROOT_RESERVE)
    at_wave_boundary = attempted > 0 and attempted % WAVE_SIZE == 0

    # Cumulative terminal stops evaluated when no awaiting reviews block the boundary
    computed_terminal: str | None = None
    if at_wave_boundary and not awaiting_any and duplicates * 10 > attempted:
        computed_terminal = "duplicate_limit"
    elif attempted in (48, 60) and not awaiting_any and net_new_ctx * 100 < 8 * attempted:
        computed_terminal = "yield_limit"
    elif pending_count == 0 and not awaiting_any:
        computed_terminal = "exhausted"
    elif not awaiting_any and affordable == 0:
        computed_terminal = "verification_reserve"

    effective_terminal = tripped_stop or computed_terminal
    if effective_terminal is not None:
        return 0, effective_terminal, effective_terminal

    # Wave-boundary review gate: never advance to the next wave while an earlier wave has unreviewed passes,
    # and never finish the pilot while any passes remain unreviewed.
    if awaiting_prior_wave or (pending_count == 0 and awaiting_any):
        return 0, "review_pending", None

    # Reserve exhaustion mid-wave: stop dispatching (preserve partial wave; if any awaiting, review them first)
    if affordable == 0:
        if awaiting_any:
            return 0, "review_pending", None
        return 0, "verification_reserve", "verification_reserve"

    n = min(group_size, wave_pending_count, pending_count, affordable)
    return n, None, None


def _read_tripped_stop(stage_dir: Path) -> str | None:
    stop_path = stage_dir / STOP_FILE
    if not stop_path.exists():
        return None
    data = read(stop_path)
    reason = data.get("stop_reason")
    if reason not in TERMINAL_STOPS:
        raise ValueError(f"Corrupt Batch 7 stop record: {reason!r}")
    return reason


def _record_tripped_stop(stage_dir: Path, reason: str, report: dict[str, Any]) -> None:
    stop_path = stage_dir / STOP_FILE
    if stop_path.exists():
        existing = read(stop_path)
        if existing.get("stop_reason") not in TERMINAL_STOPS:
            raise ValueError("Corrupt existing Batch 7 stop record")
        return
    payload = {
        "stop_reason": reason,
        "attempted": report["attempted"],
        "remaining": report["remaining"],
        "duplicates": report["duplicates"],
        "duplicate_rate": report["duplicate_rate"],
        "net_new_context_families": report["net_new_context_families"],
        "reviewed_net_yield": report["reviewed_net_yield"],
        "cumulative_usd": report["cumulative_usd"],
        "ceiling_usd": CAP,
        "reviewed_inventory": report["reviewed_inventory"],
    }
    stop_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def inspect(
    base: Path = BASE,
    stage_dir: Path = STAGE_DIR,
    *,
    catalog_path: Path = BATCH7_OPERATIONS,
    group_size: int = DEFAULT_DISPATCH_GROUP,
    check_overlaps: bool = False,
    overlay: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], list[Any], list[dict[str, Any]]]:
    """Verify full Batch 7 integrity, reconcile cumulative ledger & reviews, compute next dispatch group."""
    rate_info = verify_flash_rates_and_reserve()
    prompt_info = verify_pinned_prompts()
    if not catalog_path.exists() or file_sha256(catalog_path) != CATALOG_SHA256:
        raise ValueError("Batch 7 catalog missing or digest mismatch")
    verify_checkpoint6_snapshot(base)
    if (stage_dir / MARKER_FILE).exists():
        raise ValueError("Unresolved in-flight Batch 7 group. Reconcile manually before restart.")

    ov = overlay if overlay is not None else validate_hardening_decision_overlay(base=base)
    snap6 = base / "checkpoint6_snapshot"
    queue_path = stage_dir / BATCH7_QUEUE
    if not queue_path.exists():
        raise ValueError("Batch 7 queue not staged yet. Run with --stage first.")

    # Verify queue exact bytes match 1,440 prefix + 60 Batch 7 items
    prefix_path = snap6 / BATCH6_QUEUE
    pilot_path = snap6 / "r4_pilot_roots_v1.json"
    _, new_items = build_batch7_items(prefix_path, pilot_path, catalog_path)
    expected_queue_bytes = prefix_path.read_bytes() + "".join(
        json.dumps(item.to_dict(), ensure_ascii=False) + "\n" for item in new_items
    ).encode("utf-8")
    if queue_path.read_bytes() != expected_queue_bytes:
        raise ValueError("Staged Batch 7 queue modified or differs from pinned catalog")

    eligible_60_ids = [it.seed_id for it in new_items]
    ids_hash = hashlib.sha256(("\n".join(eligible_60_ids) + "\n").encode("utf-8")).hexdigest()
    if len(eligible_60_ids) != MAX_ATTEMPTS or ids_hash != APPROVED_60_IDS_SHA256:
        raise ValueError("Approved 60-ID list digest mismatch")

    attempts = _read_jsonl(stage_dir / STATE_FILE)
    b7_sft = _read_jsonl(stage_dir / SFT_FILE)
    b7_rl = _read_jsonl(stage_dir / RL_FILE)
    b7_reviews = _read_jsonl(stage_dir / REVIEW_FILE)

    # Check Stage 1 SFT/RL pair integrity & no duplicate attempts
    attempted_ids = [r["seed_id"] for r in attempts]
    if len(attempted_ids) != len(set(attempted_ids)):
        raise ValueError("Duplicate seed_id in Batch 7 state (replay detected)")
    if len(attempts) > MAX_ATTEMPTS or set(attempted_ids) != set(eligible_60_ids[: len(attempts)]):
        raise ValueError("Out-of-order or unexpected Batch 7 attempt history")

    pass_ids = {r["seed_id"] for r in attempts if r["status"] == "pass"}
    if {r["id"] for r in b7_sft} != pass_ids or {r["id"] for r in b7_rl} != pass_ids:
        raise ValueError("Batch 7 SFT/RL records do not match passing state rows")

    combined_pairs = {
        "sft": ov["pairs"]["sft"] + b7_sft,
        "rl": ov["pairs"]["rl"] + b7_rl,
        "repairs": ov["pairs"]["repairs"],
    }
    check_pairs(**combined_pairs)
    if check_overlaps:
        _audit_overlaps(combined_pairs["sft"])

    # Load pending Batch 7 items
    history = _read_jsonl(queue_path)
    excluded_ids = {r["seed_id"] for r in history[:1440]} | set(attempted_ids)
    pending = load_pending_queue_items(
        queue_path,
        attempted_seed_ids=excluded_ids,
        pilot_roots_path=pilot_path,
    )
    if (
        len(pending) + len(attempts) != MAX_ATTEMPTS
        or any(it.batch_id != 7 or it.track != "context_unit" or it.model != "deepseek-flash" for it in pending)
        or [it.seed_id for it in pending] != eligible_60_ids[len(attempts) :]
    ):
        raise ValueError("Unexpected pending Batch 7 operation list")

    # Reconcile cumulative ledger and call log strictly against Checkpoint 6
    old_ledger = read(snap6 / "r4_budget_state.json")
    stage_ledger = read(stage_dir / BUDGET_FILE)
    old_call_bytes = (snap6 / "r4_call_log.jsonl").read_bytes()
    stage_call_bytes = (stage_dir / CALL_LOG_FILE).read_bytes()
    if not stage_call_bytes.startswith(old_call_bytes):
        raise ValueError("Batch 7 call log prefix differs from Checkpoint 6 snapshot")
    if round(old_ledger["usd_spent_exact"], 9) != START:
        raise ValueError(f"Checkpoint 6 ledger start mismatch: {old_ledger['usd_spent_exact']}")
    offset = len(old_call_bytes.splitlines())
    calls = _read_jsonl(stage_dir / CALL_LOG_FILE)[offset:]
    _check_batch7_calls(attempts, calls, old_ledger, stage_ledger)

    # Recluster full inventory and apply all prior conservative blocks + Batch 7 reviews
    summary, awaiting, net_new_ctx = quality_batch7(
        ov["pairs"]["sft"],
        ov["all_conservative_flags"],
        b7_sft,
        b7_reviews,
    )

    spent = stage_ledger["usd_spent_exact"]
    duplicates = sum(r["status"] == "dedup_dropped_r4_dup" for r in attempts)
    tripped_stop = _read_tripped_stop(stage_dir)

    if pending:
        active_wave = _wave_index(pending[0].seed_id)
        wave_pending = [it for it in pending if _wave_index(it.seed_id) == active_wave]
        awaiting_prior_wave = any(_wave_index(sid) < active_wave for sid in awaiting)
    else:
        active_wave = None
        wave_pending = []
        awaiting_prior_wave = bool(awaiting)

    n, stop_reason, effective_terminal = compute_dispatch_and_stop(
        spent=spent,
        attempted=len(attempts),
        pending_count=len(pending),
        wave_pending_count=len(wave_pending),
        duplicates=duplicates,
        net_new_ctx=net_new_ctx,
        awaiting_prior_wave=awaiting_prior_wave,
        awaiting_any=bool(awaiting),
        tripped_stop=tripped_stop,
        group_size=group_size,
    )

    gate_counts = Counter(r.get("quality_gate_status", "not_run") for r in attempts)
    report = {
        "batch_id": 7,
        "stage": "stage1_context_pilot",
        "catalog_sha256": CATALOG_SHA256,
        "approved_60_ids_sha256": APPROVED_60_IDS_SHA256,
        "prompt_versions": prompt_info,
        "rates": rate_info,
        "attempted": len(attempts),
        "remaining": len(pending),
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
        "reviewed_accepts": sum(r["decision"] == "accept" for r in b7_reviews),
        "reviewed_excludes": sum(r["decision"] == "exclude" for r in b7_reviews),
        "reviewed_quarantines": sum(r["decision"] == "quarantine" for r in b7_reviews),
        "awaiting_review": sorted(awaiting),
        "net_new_context_families": net_new_ctx,
        "reviewed_net_yield": round(net_new_ctx / max(len(attempts), 1), 6),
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
    """Execute one authorized Flash-only Stage 1 dispatch group with revised prompts + quality gate."""
    if not group:
        raise ValueError("No authorized Batch 7 dispatch remaining or wave review required")
    verify_flash_rates_and_reserve()
    verify_pinned_prompts()
    if any(
        item.batch_id != 7 or item.track != "context_unit" or item.model != "deepseek-flash"
        for item in group
    ):
        raise ValueError("Invalid item in Batch 7 Stage 1 dispatch")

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

    client = _Batch7Client(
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
        raise ValueError("Insufficient available USD balance for Batch 7 Stage 1")
    client.check_gates(additional_reserve_usd=len(group) * ROOT_RESERVE)
    print(
        f"{version} | {reason} | funds verified | dispatching {len(group)} roots "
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
    (stage_dir / MARKER_FILE).rename(stage_dir / f"r4_batch7_group_{group[0].seed_id}.json")


def review(
    stage_dir: Path,
    awaiting: dict[str, dict[str, Any]],
    plan: dict[str, dict[str, Any]],
) -> None:
    """Run two isolated Docker Swift 5 -Onone boundary probes per awaiting candidate. Never alter source tests."""
    if not awaiting or set(plan) != set(awaiting):
        raise ValueError(
            f"Supply one disposition for every awaiting Batch 7 row: expected {sorted(awaiting)}"
        )
    with CompilePool(workers=2, image=IMAGE) as pool:
        for key, row in sorted(awaiting.items()):
            entry = plan[key]
            note = str(entry.get("note") or "").strip()
            probe = str(entry.get("probe") or "").strip()
            requested_decision = str(entry.get("decision") or "").strip()
            if not note:
                raise ValueError(f"Missing contract review note for {key}")
            if requested_decision not in ("accept", "exclude", "quarantine"):
                raise ValueError(f"Invalid review decision {requested_decision!r} for {key}")

            status = "contract_rejected" if requested_decision == "exclude" else "quarantined"
            runs: int | None = None
            if probe:
                norm = lambda s: re.sub(r"\s+", "", s)
                if "assert(" not in probe and "assertionFailure(" not in probe:
                    raise ValueError(f"Probe for {key} must contain an assertion")
                if norm(probe) in norm(row["tests"]):
                    raise ValueError(f"Expected a fresh boundary probe not duplicated in source tests for {key}")
                _, status, diag = verify_in_docker_deterministic(
                    pool, row["context"], extract_code(row["assistant"]), probe, determinism_runs=2
                )
                if "compile_error" in status:
                    raise ValueError(f"Check diagnostic syntax for {key}: {diag[:300]}")
                runs = 2

            if requested_decision == "accept":
                if not (status == "pass" and runs == 2 and probe and row.get("independently_verified")):
                    raise ValueError(
                        f"Cannot accept {key}: status={status}, runs={runs}, "
                        f"indep={row.get('independently_verified')}"
                    )
                final_decision = "accept"
            else:
                final_decision = requested_decision

            append(
                stage_dir / REVIEW_FILE,
                {
                    "id": key,
                    "family_id": row["family_id"],
                    "source_sha256": fingerprint(row),
                    "note": note,
                    "probe": probe,
                    "status": status,
                    "runs": runs,
                    "decision": final_decision,
                },
            )
            print(key, status, final_decision, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Round 4 §2 Batch 7 Stage 1 context pilot launcher")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--stage", action="store_true", help="Stage separate Batch 7 queue and ledger")
    mode.add_argument("--authorize-paid-batch7-group", action="store_true", help="Dispatch next group")
    mode.add_argument(
        "--authorize-paid-batch7-wave",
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
        ov = validate_hardening_decision_overlay(base=BASE)
        if args.stage:
            stage_batch7(BASE, STAGE_DIR, overlay=ov)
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

        if args.authorize_paid_batch7_group:
            generate(BASE, STAGE_DIR, group, all_sft)
            result, *_ = inspect(BASE, STAGE_DIR, group_size=args.group_size, overlay=ov)
        elif args.authorize_paid_batch7_wave:
            if not group:
                raise ValueError("No authorized Batch 7 work remaining or wave review required")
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
