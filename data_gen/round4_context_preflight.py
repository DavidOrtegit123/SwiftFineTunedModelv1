"""Offline only. No client, Swift execution, dispatch path or dataset writes."""
import hashlib
import json
import math
import re

from data_gen import deepseek_client as api
from data_gen import round4_context_checks as checks
from data_gen.round4_context_pilot import MODEL, LIMITS, TOPICS, stop

OBJECTIVES = (
    "Frame a typed Data payload using byte stuffing. Escape both adjacent escape and delimiter bytes independently, leaving frame boundaries literal.",
    "Transfer integer ballast between typed tanks. Reject source shortage before destination overflow. On success preserve total volume and report both levels, including exact fill.",
    "Compute glyph line width using typed glyphs and directed kerning pairs. Reverse a pair and check overlapping adjacent adjustments.",
    "Detect a torn read from a supplied scripted actor. Await epoch, payload, epoch in order. Accept only equal even epochs. Reject equal odd and changed epochs. Verify the call trace without concurrent writers.",
    "Rebase a typed Foundation IndexPath after sibling insertion under one parent. Shift only the affected child component, preserving deeper components and unrelated branches.",
    "Read a typed punch card with an orientation notch. Reject a reversed notch before malformed columns. Report the first column with multiple punches and distinguish a blank column from row zero.",
    "Apply a typed transparent stencil to a rectangular mosaic. Clip outside cells. Opaque zero clears while transparency preserves.",
    "Advance a supplied MainActor focus ring past disabled controls. Verify wraparound and unchanged focus when all are disabled. Read state after awaiting.",
    "Audit a typed text field against a supplied Foundation CharacterSet. Return the first disallowed Unicode scalar and scalar offset. Contrast a combining mark with a precomposed character.",
    "Redeem a coat-check ticket against a typed rack snapshot. Distinguish a vacant hook from a mismatched ticket on an occupied hook. Return the associated item on success.",
    "Transpose typed six-dot Braille cells into three printed scan lines. Check asymmetric columns and preserve interior blank cells.",
    "Route typed commands sequentially through a supplied actor spool. Return ordered acknowledgments. Repeated close is idempotent and later writes are refused.",
)
FIELDS = {
    "task": "Complete bounded behavior, ordering, ties, errors and precedence. No solution hints, declaration instructions or generic boilerplate.",
    "context": "Complete internal Swift types only. No target function, stub or global test data.",
    "signature": "Single-line global func signature without braces using a supplied non-error type directly.",
    "body": "Correct inner Swift function body only, without outer braces or helpers.",
    "wrong": "Distinct compiling nontrapping incorrect inner body. A test must fail by assertion, never by overflow.",
    "cases": "Array of 3–6 distinct self-contained Swift strings, each calling the target and ending in a separate single-line assert. Bind try and await before assertions. One enclosing do block allowed. Trace expected results for normal, boundary and failure or no-op cases.",
}
RULES = ("Return only one JSON object with exactly the required keys below. Each value is a nonempty "
         "string except cases. Use bounded integers or exact discrete values. No nonfinite values, "
         "imports, comments, output, traps, files, network, clocks, randomness, task creation, sleeps, "
         "yields or scheduler assumptions. Only sequential awaits. No Markdown.\n")
CONTRACT = ("task", "context", "signature")
BLIND = ("body", "cases")


def messages(i, contract=None):
    if not 0 <= i < len(OBJECTIVES):
        raise ValueError("slot")
    if contract is None:
        keys = FIELDS
        request = "Design one small supplied-context task. Objective: " + OBJECTIVES[i]
    else:
        keys = BLIND
        request = ('Independently derive implementation and tests. If ambiguous return only '
                   '{"ambiguous":true}. Contract: ' + json.dumps({k: contract[k] for k in CONTRACT}))
    schema = "\n".join(f"{key}: {FIELDS[key]}" for key in keys)
    return [dict(role="system", content="Swift 6.4 Linux, Swift 5 language mode, Foundation imported."),
            dict(role="user", content=RULES + schema + "\n" + request)]


def unique_object(pairs):
    if len(dict(pairs)) != len(pairs):
        raise checks.Reject("duplicate JSON key")
    return dict(pairs)


def validate(raw, author=None):
    """Static shape only. Never infer test correctness or eligibility from this result."""
    try:
        obj = json.loads(raw, object_pairs_hook=unique_object)
    except (ValueError, TypeError) as exc:
        raise checks.Reject("invalid JSON") from exc
    checks.require(isinstance(obj, dict), "object")
    if author is not None and set(obj) == {"ambiguous"} and obj["ambiguous"] is True:
        raise checks.Reject("ambiguous")
    keys = FIELDS if author is None else BLIND
    errors = sorted(set(obj) - set(keys))
    for key in keys:
        if key != "cases" and (not isinstance(obj.get(key), str) or not obj[key].strip()):
            errors.append("missing or invalid " + key)
    cases = obj.get("cases")
    if not (isinstance(cases, list) and 3 <= len(cases) <= 6
            and all(isinstance(x, str) and x.strip() for x in cases)
            and len({x.strip() for x in cases}) == len(cases)):
        errors.append("invalid cases")
    if author is None:
        try:
            contract = checks.contract(obj)
        except checks.Reject as exc:
            errors.append(str(exc))
    else:
        contract = checks.contract(author)
    checks.require(not errors, ", ".join(errors))
    if author is None:
        checks.require(obj["body"].strip() != obj["wrong"].strip(), "identical control")
    else:
        checks.require({x.strip() for x in cases} !=
                       {x.strip() for x in author["cases"]}, "identical suite")
    for part in [contract["context"], obj["body"], obj.get("wrong", ""), *cases]:
        code = checks.masked(part)
        checks.require(not re.search(r"\.\s*(?:nan|infinity|signalingNaN)\b", code, re.I), "nonfinite")
        checks.require(not re.search(r"\bTask\s*\.\s*yield\b", code), "scheduler")
    checks.materialize(contract, obj)
    if author is None:
        checks.materialize(contract, dict(body=obj["wrong"], cases=cases))
    return obj


def replay():
    """Bind historical findings to immutable receipts. No new execution or admission."""
    root = checks.ROOT / "context_flash_1214"
    manifest = (root / "sha256.json").read_bytes()
    checks.require(hashlib.sha256(manifest).hexdigest() ==
                   "bee540748bb02edba9db521242eb89d62e09e12d430db851368176f175c5ab56", "manifest")
    for name, digest in json.loads(manifest).items():
        checks.require(hashlib.sha256((root / name).read_bytes()).hexdigest() == digest, name)
    findings = {2: "scoped shape only, control can overflow", 3: "prior Docker failure",
                7: "duplicate r3_algo_0699"}
    for n in range(1, 9):
        receipt = json.loads((root / f"ctx1214_{n:02}_author_receipt.json").read_text())
        try:
            validate(receipt["reply"])
        except checks.Reject as exc:
            findings[n] = str(exc)
    return dict(sorted(findings.items()))


def check_receipt(event, i, author, spend, cap):
    """Verify order, prompt, reservation and exact simulated off-peak charge."""
    require = checks.require
    blind = author is not None
    role = "blind" if blind else "author"
    require(event["slot"] == i and event["role"] == role, "journal order")
    prompt = messages(i, author)
    limit = LIMITS[int(blind)]
    reserve = api.estimate_worst_case_request_cost_usd(MODEL, prompt, limit, is_off_peak=True)
    require(event["reserve"] == reserve and spend + reserve <= cap, "reservation")
    require(event["prompt"] == prompt and event["off_peak"] is True, "request")
    _, hit, miss, comp = api.validate_raw_usage(event["usage"], messages=prompt, max_tokens=limit)
    cost = api.estimate_cost_usd(MODEL, hit, miss, comp, is_off_peak=True)
    require(cost == event["cost"] and cost <= reserve, "charge")
    return cost


def mock_journal(events, *, cap, namespace="context_redesign_mock", stopped=False):
    """Replay simulated off-peak receipts in memory. Evidence labels are mock inputs only."""
    require = checks.require
    require(namespace == "context_redesign_mock" and stopped is False, "blocked namespace")
    require(math.isfinite(cap) and cap >= 0, "cap")
    require(len(OBJECTIVES) == len(set(OBJECTIVES)) == 12, "roster")
    rows, spend, author, reason = [], 0.0, None, ""
    for event in events:
        require(not reason, "terminal")
        i = len(rows)
        blind = author is not None
        spend += check_receipt(event, i, author, spend, cap)
        row = dict(topic=TOPICS[i % 4], status="rejected")
        try:
            response = validate(event["reply"], author)
        except checks.Reject:
            require(event["outcome"] == "rejected", "invalid response")
        else:
            outcome = event["outcome"]
            require(outcome in ("duplicate", "rejected", "pass"), "outcome")
            if outcome == "duplicate":
                row["status"] = "duplicate"
            elif outcome == "pass":
                # Refuse generic nonzero exits, including overflow in a wrong body.
                require(event["wrong"] == "assertion" and event["stub"] == "trap", "control")
                runs = event["runs"]
                require(isinstance(runs, list) and len(runs) == (6 if blind else 2)
                        and all(run is True for run in runs), "cross checks")
                if not blind:
                    author = response
                    continue
                require(type(event["accepted"]) is bool, "review")
                row.update(status="review", pair=True, accepted=event["accepted"])
        rows.append(row)
        author = None
        reason = stop(rows)
        if len({r["topic"] for r in rows if r.get("accepted")}) >= 3:
            reason = reason or "target"
    require(author is None and (reason or len(rows) % 4 == 0), "interrupted")
    return dict(attempts=len(rows), calls=len(events), spend=spend, stop=reason)


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))
