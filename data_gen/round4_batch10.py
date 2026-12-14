"""Batch 10 (OFFLINE SAFEGUARDED LAUNCHER — NO PAID AUTHORIZATION YET):
36-root (3 waves of 12) context-only Flash launcher with all three Batch 9 review fixes:

1. Hard group-size cap (`MAX_DISPATCH_GROUP = 4`) enforced at BOTH planning
   (`compute_dispatch_and_stop`) and dispatch (`generate`) BEFORE any client access.
2. Ordered, complete, non-overlapping group journal coverage of the attempted prefix
   (`verify_group_journals`), allowing out-of-order completion within a group while
   failing closed on missing journals, gaps, overlaps, or >4 groups.
3. In-flight evidence and charge reconciliation (`reconcile_inflight_group`) executed
   WHILE `MARKER_FILE` still protects the group — only renaming the marker to the
   completed group journal after state, SFT/RL, call log, and budget ledger reconcile
   cleanly with zero uncertain charges.

Strictly offline until explicit user approval. Preserves Checkpoint 9 and all prior
snapshots, stops, and frozen rules completely untouched.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
from pathlib import Path
import threading
from typing import Any, Callable

from data_gen.dedup import CorpusDedupIndex, HeldOutDedup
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
from data_gen.round4_batch5 import IMAGE, append, read
from data_gen.round4_batch6 import BASE
from data_gen.round4_batch8_prep import MAX_FRAMED_INPUT_BYTES
from data_gen.round4_batch9 import (
    BUDGET_FILE as B9_BUDGET_FILE,
    CALL_LOG_FILE as B9_CALL_LOG_FILE,
    EXPECTED_FLASH_OFF_PEAK_RATES,
    GENERICS_CATEGORY,
    ROOT_RESERVE,
    TERMINAL_STOPS,
    TRACK_TARGET,
    VALID_CONTEXT_CATEGORIES,
    _expected_slots_from_items,
    _validate_b9_blind_fields,
)
from data_gen.round4_batch10_prep import (
    BATCH10_OPERATIONS,
    BATCH10_TOTAL,
    BATCH10_WAVE_SIZE,
    build_batch10_items,
)
from data_gen.round4_checkpoint9_control import (
    BATCH9_FINAL_USD,
)
from data_gen.round4_deepseek_synth import (
    load_prior_v3_index,
    process_one_r4_queue_item,
)
from data_gen.round4_lineage import _read_jsonl
from eval.sandbox import CompilePool, swift_version

STAGE_DIR = BASE / "batch10"
BATCH10_QUEUE = "r4_batch10_queue.jsonl"
STATE_FILE = "r4_batch10_state.jsonl"
SFT_FILE = "r4_batch10_sft.jsonl"
RL_FILE = "r4_batch10_rl.jsonl"
REVIEW_FILE = "r4_batch10_review_queue.jsonl"
MARKER_FILE = "r4_batch10_inflight.json"
STOP_FILE = "r4_batch10_stop.json"
REPORT_FILE = "r4_batch10_report.json"
BUDGET_FILE = "r4_batch10_budget_state.json"
CALL_LOG_FILE = "r4_batch10_call_log.jsonl"
LOCK_FILE = "r4_batch10.lock"
GROUP_JOURNAL_PREFIX = "r4_batch10_group_"

START = BATCH9_FINAL_USD  # 2.106333146
PROPOSED_INCREMENT_CAP = 0.05  # Fresh proposed cap for 36 context attempts (subject to user approval)
CAP = round(START + PROPOSED_INCREMENT_CAP, 9)  # 2.156333146
MAX_ATTEMPTS = BATCH10_TOTAL  # 36
WAVE_SIZE = BATCH10_WAVE_SIZE  # 12
MAX_DISPATCH_GROUP = 4
DEFAULT_DISPATCH_GROUP = 4
BASELINE_ALGO = 75
BASELINE_CTX = 51

# Non-generic breadth thresholds at wave boundaries for 36-attempt sample:
# attempted -> (min_non_generic_gains, min_distinct_non_generic_categories)
NON_GENERIC_BREADTH_THRESHOLDS: dict[int, tuple[int, int]] = {
    24: (2, 2),
    36: (3, 3),
}


def _wave_index(seed_id: str) -> int:
    seq = int(seed_id.rsplit("_", 1)[1])
    if not 1681 <= seq <= 1716:
        raise ValueError(f"Seed ID outside Batch 10 range (001681..001716): {seed_id}")
    return (seq - 1681) // WAVE_SIZE + 1


def verify_flash_rates_and_reserve() -> dict[str, Any]:
    rates = OFF_PEAK_PRICING_PER_1M.get("deepseek-flash")
    if rates != EXPECTED_FLASH_OFF_PEAK_RATES:
        raise ValueError(
            f"Unexpected deepseek-flash off-peak rates: {rates!r} != {EXPECTED_FLASH_OFF_PEAK_RATES!r}"
        )
    max_prompt_tokens = max_prompt_tokens_for_framed_bytes(MAX_FRAMED_INPUT_BYTES)
    worst_gen = estimate_cost_usd("deepseek-flash", 0, max_prompt_tokens, 2000, is_off_peak=True)
    worst_blind = estimate_cost_usd("deepseek-flash", 0, max_prompt_tokens, 1600, is_off_peak=True)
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
    start_usd: float = START,
    cap_usd: float = CAP,
    max_attempts: int = MAX_ATTEMPTS,
) -> tuple[int, str | None, str | None]:
    """Compute (next_dispatch_size, stop_reason, terminal_stop) with hard MAX_DISPATCH_GROUP = 4."""
    if not start_usd <= round(spent, 9) <= cap_usd:
        raise ValueError(f"Batch 10 cumulative spend ${spent:.9f} outside [{start_usd}, {cap_usd}]")
    if not 0 <= attempted <= max_attempts:
        raise ValueError(f"Invalid Batch 10 attempts: {attempted}")
    if type(group_size) is not int or group_size < 1 or group_size > MAX_DISPATCH_GROUP:
        raise ValueError(
            f"Invalid dispatch group_size {group_size!r}: must be an int in 1..{MAX_DISPATCH_GROUP}"
        )

    affordable = int((cap_usd - spent + 1e-12) / ROOT_RESERVE)
    at_wave_boundary = attempted > 0 and attempted % WAVE_SIZE == 0
    target_met = (BASELINE_CTX + net_new_ctx) >= TRACK_TARGET

    computed_terminal: str | None = None
    if at_wave_boundary and not awaiting_any:
        if duplicates * 10 > attempted:
            computed_terminal = "duplicate_limit"
        elif attempted >= 36 and net_new_ctx * 100 < 8 * attempted:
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

    if (at_wave_boundary and awaiting_any) or awaiting_prior_wave or (
        remaining_dispatchable_count == 0 and awaiting_any
    ):
        return 0, "review_pending", None

    if affordable == 0:
        if awaiting_any:
            return 0, "review_pending", None
        return 0, "verification_reserve", "verification_reserve"

    n = min(group_size, MAX_DISPATCH_GROUP, active_wave_pending_count, remaining_dispatchable_count, affordable)
    return n, None, None


def verify_group_journals(
    stage_dir: Path,
    queue_order_ids: list[str],
    attempts: list[dict[str, Any]],
    *,
    journal_prefix: str = GROUP_JOURNAL_PREFIX,
    max_group_size: int = MAX_DISPATCH_GROUP,
) -> list[list[str]]:
    """Require ordered, complete, non-overlapping group journal coverage of the attempted prefix.

    Allows out-of-order completion *within* a group in `attempts`, while rejecting:
    - missing or extra group journals,
    - any group of size < 1 or > max_group_size (4),
    - overlapping seed IDs across groups,
    - non-contiguous or out-of-order group coverage relative to `queue_order_ids[:len(attempts)]`,
    - mismatch between journal filename (`<prefix><first_seed>.json`) and first element,
    - mismatch between attempted seed IDs and the journal-covered prefix.
    """
    journal_paths = sorted(stage_dir.glob(f"{journal_prefix}*.json"))
    attempted_ids = [r["seed_id"] for r in attempts]
    if len(attempted_ids) != len(set(attempted_ids)):
        raise ValueError("Duplicate seed_id in state attempts")
    expected_prefix = queue_order_ids[: len(attempts)]

    if len(attempts) == 0:
        if journal_paths:
            raise ValueError(
                f"Unexpected group journal(s) present with zero attempts: {[p.name for p in journal_paths]}"
            )
        return []

    if not journal_paths:
        raise ValueError(
            f"Missing group journals for {len(attempts)} attempted roots (fail-closed)"
        )

    groups: list[list[str]] = []
    covered: list[str] = []
    seen: set[str] = set()
    for jp in journal_paths:
        data = read(jp)
        if not isinstance(data, list) or not all(isinstance(x, str) and x for x in data):
            raise ValueError(f"Malformed group journal {jp.name}: {data!r}")
        if not 1 <= len(data) <= max_group_size:
            raise ValueError(
                f"Group journal {jp.name} has invalid size {len(data)} (must be 1..{max_group_size})"
            )
        expected_name = f"{journal_prefix}{data[0]}.json"
        if jp.name != expected_name:
            raise ValueError(
                f"Group journal filename mismatch: {jp.name} != {expected_name}"
            )
        for sid in data:
            if sid in seen:
                raise ValueError(f"Overlapping seed_id {sid} across group journals")
            seen.add(sid)
            covered.append(sid)
        groups.append(data)

    if covered != expected_prefix:
        raise ValueError(
            f"Group journals do not form an ordered, complete, non-overlapping prefix: "
            f"covered={covered!r} vs expected={expected_prefix!r}"
        )

    # Allow out-of-order completion WITHIN each group, but require exact set equality on the attempted prefix
    # and require every attempt to belong to its covered prefix (no future-group leakage).
    if set(attempted_ids) != set(expected_prefix):
        raise ValueError(
            f"Attempted seed IDs {sorted(attempted_ids)} differ from journaled prefix {sorted(expected_prefix)}"
        )

    return groups


def check_batch10_calls(
    attempts: list[dict[str, Any]],
    calls: list[dict[str, Any]],
    prior_ledger: dict[str, Any],
    current_ledger: dict[str, Any],
    *,
    expected_slots: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Fail-closed reconciliation of charges, usage, and ledgers (rejects uncertain charges or retries)."""
    by_seed: dict[str, dict[str, Any]] = {}
    for rec in attempts:
        sid = rec.get("seed_id")
        if not isinstance(sid, str) or sid in by_seed:
            raise ValueError(f"Duplicate or invalid seed_id in Batch 10 attempts: {sid!r}")
        if expected_slots is not None:
            slot = expected_slots.get(sid)
            if slot is None:
                raise ValueError(f"Attempt seed_id not in pinned Batch 10 slots: {sid}")
            for field in ("root_id", "family_id", "root_fingerprint", "track", "category", "batch_id"):
                if rec.get(field) != slot[field]:
                    raise ValueError(
                        f"Attempt slot mismatch for {sid}.{field}: {rec.get(field)!r} != {slot[field]!r}"
                    )
            if rec.get("model") != "deepseek-flash" or rec.get("requested_model") not in (None, "deepseek-flash"):
                raise ValueError(f"Unexpected model in Batch 10 attempt {sid}: {rec.get('model')!r}")
        by_seed[sid] = rec

    roles: set[tuple[str, str]] = set()
    total = prior_ledger["usd_spent_exact"]
    for c in calls:
        if c.get("status") != "ok" or c.get("attempt") != 1 or c.get("charge_uncertain"):
            raise ValueError(f"Unresolved, uncertain, or retried Batch 10 call: {c}")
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
            raise ValueError(f"Unexpected or repeated Batch 10 charge: {seed}/{role}")
        roles.add((seed, role))
        for field in ("cache_hit_tokens", "cache_miss_tokens", "completion_tokens"):
            val = c.get(field)
            if type(val) is not int or val < 0:
                raise ValueError(f"Invalid Batch 10 usage field {field} on {seed}/{role}")
        if c["cache_hit_tokens"] + c["cache_miss_tokens"] <= 0 or c["completion_tokens"] <= 0:
            raise ValueError(f"Implausible zero token count in Batch 10 call log for {seed}/{role}")
        cost = estimate_cost_usd(
            c["model"],
            c["cache_hit_tokens"],
            c["cache_miss_tokens"],
            c["completion_tokens"],
            is_off_peak=True,
        )
        if round(cost, 8) != c.get("cost_usd"):
            raise ValueError(f"Batch 10 logged charge differs from token cost for {seed}/{role}")
        total += cost

    for seed, rec in by_seed.items():
        if (seed, "gen") not in roles:
            raise ValueError(f"Missing Batch 10 gen charge for {seed}")
        if rec.get("repaired") or rec.get("repair_attempted") or rec.get("status") == "exception":
            raise ValueError(f"Disallowed repair or exception in Batch 10 state: {seed}")
        indep_status = rec.get("indep_status")
        if indep_status == "skipped_budget":
            raise ValueError(f"Incomplete blind verification (skipped_budget) for {seed}")
        indep_attempted = rec.get("indep_attempted") is True
        indep_verified = rec.get("independently_verified") is True
        verify_cost = float(rec.get("verify_cost_usd") or 0.0)
        has_attempted_status = indep_status not in (None, "", "skipped", "skipped_repaired")
        blind_attempted = indep_attempted or indep_verified or has_attempted_status or verify_cost > 0.0
        if rec.get("status") == "pass" and not blind_attempted:
            raise ValueError(f"Passing Batch 10 attempt missing blind verification record: {seed}")
        if indep_verified and (not indep_attempted or indep_status != "indep_pass"):
            raise ValueError(f"Inconsistent blind verification fields on attempt {seed}")
        if blind_attempted and (seed, "indep_verify") not in roles:
            raise ValueError(f"Missing Batch 10 indep_verify charge for {seed}")
        if not blind_attempted and (seed, "indep_verify") in roles:
            raise ValueError(f"Unexpected Batch 10 indep_verify charge for {seed}")

    if current_ledger["calls"] != prior_ledger["calls"] + len(roles) or not math.isclose(
        current_ledger["usd_spent_exact"], total, rel_tol=0, abs_tol=1e-10
    ):
        raise ValueError(
            f"Batch 10 ledger differs from prior + calls: "
            f"ledger={current_ledger['usd_spent_exact']} vs expected={total}"
        )
    for k in ("cache_hit_tokens", "cache_miss_tokens", "completion_tokens"):
        if current_ledger[k] != prior_ledger[k] + sum(c[k] for c in calls):
            raise ValueError(f"Batch 10 token count mismatch for {k}")


def reconcile_inflight_group(
    *,
    stage_dir: Path,
    group_ids: list[str],
    prior_ledger: dict[str, Any],
    prior_call_offset: int,
    expected_slots: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Reconcile state, SFT/RL records, call log, and budget ledger WHILE `MARKER_FILE` is still active.

    Must pass completely before `MARKER_FILE` is renamed to the completed group journal.
    Fails closed on interruption, missing records, uncertain charges, or ledger mismatch.
    """
    marker_path = stage_dir / MARKER_FILE
    if not marker_path.exists():
        raise ValueError("In-flight marker missing during pre-completion reconciliation")
    marker_ids = read(marker_path)
    if marker_ids != group_ids:
        raise ValueError(f"In-flight marker contents {marker_ids!r} != group {group_ids!r}")

    attempts = _read_jsonl(stage_dir / STATE_FILE)
    sft_rows = _read_jsonl(stage_dir / SFT_FILE)
    rl_rows = _read_jsonl(stage_dir / RL_FILE)

    att_ids = [r["seed_id"] for r in attempts]
    if len(att_ids) != len(set(att_ids)):
        raise ValueError("Duplicate seed_id in Batch 10 state during in-flight reconciliation")
    if not set(group_ids).issubset(set(att_ids)):
        missing = sorted(set(group_ids) - set(att_ids))
        raise ValueError(f"Incomplete in-flight group: missing state rows for {missing}")

    pass_ids = {r["seed_id"] for r in attempts if r.get("status") == "pass"}
    if {r["id"] for r in sft_rows} != pass_ids or {r["id"] for r in rl_rows} != pass_ids:
        raise ValueError("In-flight SFT/RL records do not match passing state rows")
    for row in sft_rows:
        _validate_b9_blind_fields(row)

    all_calls = _read_jsonl(stage_dir / CALL_LOG_FILE)
    batch_calls = all_calls[prior_call_offset:]
    current_ledger = read(stage_dir / BUDGET_FILE)
    check_batch10_calls(
        attempts,
        batch_calls,
        prior_ledger,
        current_ledger,
        expected_slots=expected_slots,
    )


class _Batch10Client(DeepSeekClient):
    """Strict Batch 10 Flash client: 6000-byte envelope, 6256-token bound, no retries, fail-closed."""

    def chat(self, *, model, messages, max_tokens, role, thinking=False, **kwargs):
        if thinking:
            raise BudgetExceededError("Batch 10 forbids thinking mode")
        size = framed_input_bytes(messages)
        if (
            model != "deepseek-flash"
            or size > MAX_FRAMED_INPUT_BYTES
            or max_tokens > {"gen": 2000, "indep_verify": 1600}.get(role, 0)
        ):
            raise BudgetExceededError(
                f"Outside reserved Batch 10 Flash envelope (model={model}, role={role}, "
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
            raise InvalidUsageError(f"Implausible zero token count in Batch 10 usage: {u!r}")
        if u["cache_hit_tokens"] + u["cache_miss_tokens"] != u["prompt_tokens"]:
            raise InvalidUsageError(f"Inconsistent cache split in Batch 10 usage: {u!r}")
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


def generate(
    base: Path,
    stage_dir: Path,
    group: list[Any],
    all_sft_rows: list[dict[str, Any]],
    *,
    prior_ledger: dict[str, Any],
    prior_call_offset: int,
    expected_slots: dict[str, dict[str, Any]] | None = None,
    cap_usd: float = CAP,
    client_factory: Callable[..., Any] | None = None,
    pool_factory: Callable[..., Any] | None = None,
    off_peak_check: Callable[[], tuple[bool, str]] | None = None,
    swift_version_check: Callable[..., str] | None = None,
    worker_fn: Callable[..., dict[str, Any]] | None = None,
) -> None:
    """Execute one authorized Flash-only Batch 10 dispatch group with all 3 Batch 9 review fixes.

    1. Rejects empty or >4 groups BEFORE touching any client or network.
    2. Never opens a group if MARKER_FILE already exists.
    3. Reconciles state, SFT/RL, call log, and ledger WHILE MARKER_FILE still protects the group,
       renaming MARKER_FILE to `r4_batch10_group_<first_seed>.json` only after reconciliation succeeds.
    """
    if not group:
        raise ValueError("No authorized Batch 10 dispatch remaining or wave review required")
    if len(group) > MAX_DISPATCH_GROUP:
        raise ValueError(
            f"Refusing to dispatch group of {len(group)} roots: exceeds MAX_DISPATCH_GROUP ({MAX_DISPATCH_GROUP})"
        )
    if (stage_dir / MARKER_FILE).exists():
        raise ValueError("Unresolved in-flight Batch 10 marker present; reconcile manually before dispatch")

    verify_flash_rates_and_reserve()
    if any(
        item.batch_id != 10 or item.track != "context_unit" or item.model != "deepseek-flash"
        for item in group
    ):
        raise ValueError("Invalid item in Batch 10 dispatch")

    safe, reason = (off_peak_check or is_off_peak_utc)()
    if not safe:
        raise ValueError(reason)
    version = (swift_version_check or swift_version)(image=IMAGE, backend="docker")
    if "Swift version 6.4" not in version:
        raise ValueError(version)

    public, prior, current = HeldOutDedup(), load_prior_v3_index(), CorpusDedupIndex()
    for row in all_sft_rows:
        current.add_record(row, label=row["id"])

    client = (client_factory or _Batch10Client)(
        max_budget_usd=cap_usd,
        off_peak_only=True,
        budget_state_path=stage_dir / BUDGET_FILE,
        call_log_path=stage_dir / CALL_LOG_FILE,
    )
    balance = client.get_balance()
    if not balance.get("is_available") or not any(
        item["currency"] == "USD" and float(item["total_balance"]) >= cap_usd - client.usage.usd_spent
        for item in balance.get("balance_infos", [])
    ):
        raise ValueError("Insufficient available USD balance for Batch 10")
    client.check_gates(additional_reserve_usd=len(group) * ROOT_RESERVE)

    group_ids = [item.seed_id for item in group]
    lock = threading.Lock()
    make_pool = pool_factory or CompilePool
    run_one = worker_fn or process_one_r4_queue_item
    with make_pool(workers=min(MAX_DISPATCH_GROUP, len(group)), image=IMAGE) as pool, ThreadPoolExecutor(
        max_workers=len(group)
    ) as executor:
        with (stage_dir / MARKER_FILE).open("x", encoding="utf-8") as f:
            json.dump(group_ids, f)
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

    # Reconcile evidence and charges WHILE MARKER_FILE still protects the group!
    reconcile_inflight_group(
        stage_dir=stage_dir,
        group_ids=group_ids,
        prior_ledger=prior_ledger,
        prior_call_offset=prior_call_offset,
        expected_slots=expected_slots,
    )
    (stage_dir / MARKER_FILE).rename(stage_dir / f"{GROUP_JOURNAL_PREFIX}{group_ids[0]}.json")
