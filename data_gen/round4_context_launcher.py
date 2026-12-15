"""Offline context redesign launcher. No transport, API keys, export or live budget."""
import argparse
import json
from pathlib import Path
import math

from data_gen import round4_context_checks as checks
from data_gen import round4_context_preflight as schema
from data_gen.round4_context_pilot import TOPICS, digest, stop

NAMESPACE = "context_redesign_v1"
PROMPTS = "3c57347b2e62bd2973fdc2c1ed7e85002d63ceecc90341adc3e7d434878e0159"


def archived_replies():
    root = checks.ROOT / "context_flash_1214"
    return {digest(json.loads((root / f"ctx1214_{n:02}_author_receipt.json").read_text())["reply"])
            for n in range(1, 9)}


def verify_archive():
    """Pinned archive and prompt roster. Shared by the fresh preflight and a verified reopen."""
    findings = schema.replay()
    checks.require(set(findings) == set(range(1, 9)) and "duplicate" in findings[7], "archive")
    prompts = [schema.messages(i) for i in range(len(schema.OBJECTIVES))]
    checks.require(digest(prompts) == PROMPTS, "prompt drift")
    return findings, prompts


def preflight():
    findings, prompts = verify_archive()
    checks.require(not (checks.ROOT / NAMESPACE).exists(), "namespace already used")
    return dict(namespace=NAMESPACE, objectives=len(prompts), archive=len(findings), dispatch=False)


def evaluate(reply, rid, author, blocked, pool, index, tokenizer, source=NAMESPACE):
    """Shared candidate checks for replay and the durable coordinator. Raises checks.Reject."""
    checks.require(digest(reply) not in blocked, "duplicate archived reply")
    response = schema.validate(reply, author)
    contract = checks.contract(author if author is not None else response)
    solution, tests, flags = checks.materialize(contract, response)
    pair = checks.views(rid, contract, solution, tests)
    for view in pair:
        view["source"] = source
    checks.screen_pair(pair, index, tokenizer)
    verify_suite(pool, contract, author, response, solution)
    return response, flags, pair


def verify_suite(pool, contract, author, response, solution):
    """Author suite first. Blind phase adds the other three combinations."""
    ctx = contract["context"]
    sig = contract["signature"]
    blind = author is not None
    if not blind:
        author = response
    wrong, _, _ = checks.materialize(contract, dict(body=author["wrong"], cases=response["cases"]))
    cases = response["cases"]
    checks.run_cases(pool, ctx, solution, cases)
    if blind:
        original, _, _ = checks.materialize(contract, author)
        checks.run_cases(pool, ctx, original, cases)
        checks.run_cases(pool, ctx, solution, author["cases"])
    checks.run_cases(pool, ctx, sig, cases, control="stub")
    checks.run_cases(pool, ctx, wrong, cases, control="wrong")


def pilot_stop(rows):
    reason = stop(rows)
    topics = {r["topic"] for r in rows if r.get("accepted")}
    if reason or len(topics) >= 3:
        return reason or "target"
    remaining = {TOPICS[i % len(TOPICS)] for i in range(len(rows), len(schema.OBJECTIVES))}
    return "unreachable" if len(topics | remaining) < 3 else ""


def replay(events, *, simulated_cap, reviews, pool, index, tokenizer):
    """Consume supplied receipts only. Review keys bind the ordered raw replies to the slot.

    Caller supplies a disposable index and pinned Docker pool. No candidate is exported.
    Missing reviews halt replay before consuming another receipt.
    """
    preflight()
    checks.require(isinstance(pool, checks.CompilePool) and pool.image == checks.IMAGE, "sandbox image")
    checks.require(math.isfinite(simulated_cap) and simulated_cap >= 0, "simulation cap")
    blocked = archived_replies()
    rows, spend, calls, reason = [], 0.0, 0, ""
    author = None
    for event in events:
        checks.require(not reason, "terminal")
        i = len(rows)
        spend += schema.check_receipt(event, i, author, spend, simulated_cap)
        calls += 1
        rid = f"{NAMESPACE}_{i+1:02}"
        if author is None:
            row = dict(id=rid, topic=TOPICS[i % 4], replies=[])
        row["replies"].append(digest(event["reply"]))
        key = digest([rid, *row["replies"]])
        try:
            response, flags, pair = evaluate(event["reply"], rid, author, blocked, pool, index, tokenizer)
        except checks.Reject as exc:
            row.update(status="duplicate" if str(exc).startswith("duplicate ") else "rejected",
                       reason=str(exc))
        else:
            checks.require(type(reviews.get(key)) is bool, "missing review "+key)
            if author is None:
                if reviews[key]:
                    author = response
                    original_pair = pair
                    row.update(flags=list(flags), counts=[len(response["cases"])])
                    continue
                row.update(status="rejected", reason="contract review")
            else:
                row["flags"].extend(flags)
                row["counts"].append(len(response["cases"]))
                row.update(status="review", pair=True, accepted=reviews[key])
                for view in original_pair + pair:
                    index.add_record(view, label=rid)
        rows.append(row)
        author = None
        reason = pilot_stop(rows)
    checks.require(author is None and rows and (reason or len(rows) % 4 == 0), "interrupted")
    return dict(rows=rows, calls=calls, simulated_spend=spend, stop=reason)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docker-replay", type=Path,
                        help="Local JSON with events, reviews and simulated_cap. Runs Swift in Docker.")
    args = parser.parse_args(argv)
    summary = preflight()
    if args.docker_replay is None:
        return summary
    data = json.loads(args.docker_replay.read_text(), object_pairs_hook=schema.unique_object)
    checks.require(isinstance(data, dict) and set(data) == {"events", "reviews", "simulated_cap"}
                   and isinstance(data["events"], list) and isinstance(data["reviews"], dict),
                   "invalid replay envelope")
    tokenizer = checks.builder.load_tokenizer()
    index = checks.history()
    with checks.CompilePool(1, image=checks.IMAGE) as pool:
        return summary | replay(**data, pool=pool, index=index, tokenizer=tokenizer)


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
