"""Batch 5: one authorized wave at a time, with a separate local quality pass."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
from pathlib import Path
import re
import threading

from data_gen.dedup import CorpusDedupIndex, HeldOutDedup, file_sha256
from data_gen.deepseek_client import is_off_peak_utc
from data_gen.round4_deepseek_synth import (
    BATCH4_ROOT_RESERVE, _Batch4Client, _check_batch_calls, extract_code,
    load_prior_v3_index, process_one_r4_queue_item, verify_in_docker_deterministic,
)
from data_gen.round4_lineage import _read_jsonl, _verify_checkpoint, reconcile_continuation
from data_gen.round4_quality import (
    FLAGS_HASH, ROOT, SNAPSHOT_HASH, check_pairs, review_checkpoint4, review_families,
)
from data_gen.round4_queue import BATCH5_QUEUE, batch5_queue, load_pending_queue_items
from data_gen.round4_split import cluster_candidate_families
from eval.sandbox import CompilePool, swift_version

BASE = ROOT / "data/synth/round4"
IMAGE = "swift@sha256:ba9cf5581a1e3995eea88826033863114e2dbca8c0e7f6af1988d7cbb3fdce40"
START = 1.972295132
CAP = 2.032295132
REVIEW = "r4_batch5_review_queue.jsonl"
MARKER = "r4_batch5_inflight.json"


def read(path):
    return json.loads(path.read_bytes())


def append(path, row):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def fingerprint(row):
    return hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()


def wave_size(spent, remaining, summary, awaiting, duplicates=0):
    if not START <= round(spent, 9) <= CAP or not 0 <= remaining <= 72:
        raise ValueError("Batch 5 budget or root count outside bounds")
    if awaiting or summary["track_minimum_met"] or duplicates * 10 > 72 - remaining:
        return 0
    return min(12, remaining, int((CAP - spent) / BATCH4_ROOT_RESERVE))


def prior_flags(base):
    path = base / "checkpoint4_review/quality_flags.jsonl"
    if file_sha256(path) != FLAGS_HASH:
        raise ValueError("Prior quality flags changed")
    return _read_jsonl(path) + [
        dict(r, decision="exclude") for batch in (3, 4)
        for r in _read_jsonl(base / f"r4_batch{batch}_review_queue.jsonl")
        if r["training_review"] == "exclude"
    ]


def quality(rows, flags, reviews):
    fresh = {r["id"]: r for r in rows if r.get("batch_id") == 5}
    checked = set()
    for review in reviews:
        key = review["id"]
        if key in checked or key not in fresh or review["source_sha256"] != fingerprint(fresh[key]):
            raise ValueError("Unmatched or repeated boundary review")
        if review["decision"] == "accept":
            if (not fresh[key]["independently_verified"] or review["status"] != "pass"
                    or not review["probe"] or review["runs"] != 2):
                raise ValueError("Missing blind or boundary verification")
        elif review["decision"] != "exclude":
            raise ValueError("Unknown decision")
        checked.add(key)
    accepted = {r["id"] for r in reviews if r["decision"] == "accept"}
    # Group before filtering so a rejected sibling can never promote a family.
    families = cluster_candidate_families(rows, strict_lineage=True)
    blocked = [dict(id=k, family_id=fresh[k]["family_id"],
                    decision="exclude" if k in checked else "quarantine")
               for k in fresh if k not in accepted]
    _, summary = review_families(families, flags + blocked)
    return summary, {k: fresh[k] for k in fresh.keys() - checked}


def inspect(base):
    _verify_checkpoint(base, 4, SNAPSHOT_HASH, True)
    if (base / MARKER).exists():
        raise ValueError("Unresolved in-flight wave. Reconcile manually before restart.")
    batch5_queue(base)
    queue = base / BATCH5_QUEUE
    snap = base / "checkpoint4_snapshot"
    records = reconcile_continuation(base, queue)
    pairs = {k: _read_jsonl(snap / f"r4_pilot_reconciled_{k}.jsonl") + records[k]
             for k in ("sft", "rl", "repairs")}
    check_pairs(**pairs)
    attempts = [r for r in records["state"] if r["batch_id"] == 5]
    history = _read_jsonl(queue)
    done = {r["seed_id"] for r in records["state"]}
    valid = history[:1222] + history[1248:1248 + len(attempts)]
    if done != {r["seed_id"] for r in valid} or len(attempts) > 72:
        raise ValueError("Unexpected attempt history or retired Batch 4 replay")
    retired = {r["seed_id"] for r in history[1222:1248]}
    pending = load_pending_queue_items(queue, attempted_seed_ids=done | retired,
                                       pilot_roots_path=base / "r4_pilot_roots_v1.json")
    if len(pending) + len(attempts) != 72 or any(i.batch_id != 5 for i in pending):
        raise ValueError("Unexpected pending operation")
    old = read(snap / "r4_budget_state.json")
    ledger = read(base / "r4_budget_state.json")
    offset = len(_read_jsonl(snap / "r4_call_log.jsonl"))
    calls = _read_jsonl(base / "r4_call_log.jsonl")[offset:]
    if (round(old["usd_spent_exact"], 9) != START
            or any(c["status"] != "ok" or c["attempt"] != 1 for c in calls)
            or any(r["repair_attempted"] or r["status"] == "exception"
                   or r.get("indep_status") == "skipped_budget" for r in attempts)):
        raise ValueError("Unresolved calls or verification state")
    _check_batch_calls(attempts, calls, old, ledger, batch_id=5)
    for k in ("cache_hit_tokens", "cache_miss_tokens", "completion_tokens"):
        if ledger[k] != old[k] + sum(c[k] for c in calls):
            raise ValueError("Token count mismatch")
    reviews = _read_jsonl(base / REVIEW) if (base / REVIEW).exists() else []
    summary, awaiting = quality(pairs["sft"], prior_flags(base), reviews)
    spent = ledger["usd_spent_exact"]
    duplicates = sum(r["status"] == "dedup_dropped_r4_dup" for r in attempts)
    n = wave_size(spent, len(pending), summary, awaiting, duplicates)
    reason = ("review_pending" if awaiting else
              "duplicate_limit" if duplicates * 10 > len(attempts) else
              "track_targets_met" if summary["track_minimum_met"] else
              "exhausted" if not pending else "verification_reserve" if not n else None)
    report = dict(batch_id=5, attempted=len(attempts), remaining=len(pending),
                  statuses=dict(Counter(r["status"] for r in attempts)),
                  calls=dict(Counter(c["role"] for c in calls)),
                  blind_passes=sum(r["independently_verified"] for r in attempts),
                  reviewed_passes=sum(r["decision"] == "accept" for r in reviews),
                  awaiting_review=sorted(awaiting), reviewed_inventory=summary,
                  increment_usd=round(spent - START, 9), cumulative_usd=round(spent, 9),
                  ceiling_usd=CAP, next_wave=n, stop_reason=reason,
                  duplicate_rate=round(duplicates / max(len(attempts), 1), 6))
    return report, awaiting, pending[:n], pairs["sft"]


def generate(base, wave, rows):
    if not wave:
        raise ValueError("No authorized work remaining or candidate review required")
    safe, reason = is_off_peak_utc()
    if not safe:
        raise ValueError(reason)
    version = swift_version(image=IMAGE, backend="docker")
    if "Swift version 6.4" not in version:
        raise ValueError(version)
    public, prior, current = HeldOutDedup(), load_prior_v3_index(), CorpusDedupIndex()
    for row in rows:
        current.add_record(row, label=row["id"])
    client = _Batch4Client(max_budget_usd=CAP, off_peak_only=True,
                           budget_state_path=base / "r4_budget_state.json",
                           call_log_path=base / "r4_call_log.jsonl")
    balance = client.get_balance()
    if not balance.get("is_available") or not any(
        item["currency"] == "USD" and float(item["total_balance"]) >= CAP - client.usage.usd_spent
        for item in balance.get("balance_infos", [])
    ):
        raise ValueError("Insufficient available balance")
    client.check_gates(additional_reserve_usd=len(wave) * BATCH4_ROOT_RESERVE)
    print(version, reason, "funds verified, roots:", len(wave), flush=True)
    lock = threading.Lock()
    with CompilePool(workers=4, image=IMAGE) as pool, ThreadPoolExecutor(max_workers=6) as executor:
        with (base / MARKER).open("x") as f:
            json.dump([item.seed_id for item in wave], f)
        futures = [executor.submit(process_one_r4_queue_item, item, client, pool, public, prior,
                                   current, lock, max_repairs=0, fallback_pro_to_flash=False)
                   for item in wave]
        try:
            for future in as_completed(futures):
                row = future.result()
                if row["status"] == "pass":
                    for kind in ("sft", "rl"):
                        append(base / f"r4_continuation_{kind}.jsonl", row.pop(kind))
                    row.pop("repair_pair")
                append(base / "r4_continuation_state.jsonl", row)
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    reconcile_continuation(base, base / BATCH5_QUEUE, save=True)
    (base / MARKER).rename(base / f"r4_batch5_wave_{wave[0].seed_id}.json")


def review(base, awaiting, plan):
    """Plan contains local diagnostic assertions only. Never change source tests."""
    if not awaiting or set(plan) != set(awaiting):
        raise ValueError("Supply one disposition for every awaiting row")
    with CompilePool(workers=2, image=IMAGE) as pool:
        for key, row in sorted(awaiting.items()):
            note, probe = plan[key]
            if not note.strip():
                raise ValueError("Missing contract review")
            status = "contract_rejected"
            if probe:
                norm = lambda s: re.sub(r"\s+", "", s)
                if not probe.startswith("assert(") or norm(probe) in norm(row["tests"]):
                    raise ValueError("Expected a new assertion")
                _, status, _ = verify_in_docker_deterministic(
                    pool, row["context"], extract_code(row["assistant"]), probe, determinism_runs=2)
                if "compile_error" in status:
                    raise ValueError(f"Check diagnostic syntax for {key}")
            decision = "accept" if status == "pass" and row["independently_verified"] else "exclude"
            append(base / REVIEW, dict(id=key, family_id=row["family_id"], source_sha256=fingerprint(row),
                                       note=note, probe=probe, status=status,
                                       runs=2 if status == "pass" else None, decision=decision))
            print(key, status, decision, flush=True)


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--authorize-paid-batch5-wave", action="store_true")
    mode.add_argument("--review", type=Path)
    mode.add_argument("--stage", action="store_true")
    args = parser.parse_args()
    with (BASE / "r4_call_log.jsonl").open("rb") as log:
        fcntl.flock(log, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.stage:
            if review_checkpoint4()["after_quarantine"]["eligible"] != {"algo_unit": 93, "context_unit": 104}:
                raise ValueError("Unexpected baseline")
            batch5_queue(BASE, stage=True)
        result, awaiting, wave, rows = inspect(BASE)
        print(json.dumps(result), flush=True)
        if args.authorize_paid_batch5_wave:
            generate(BASE, wave, rows)
        elif args.review:
            review(BASE, awaiting, read(args.review))
        else:
            return
        result, *_ = inspect(BASE)
        (BASE / "r4_batch5_report.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
