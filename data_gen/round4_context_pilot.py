"""One explicitly requested wave at a time. No resume of interrupted requests or exports."""
import argparse
import fcntl
import hashlib
import json
import math
import os

from data_gen import deepseek_client as api
from data_gen import round4_context_checks as checks

OUT = checks.ROOT / "context_flash_1214"
CAP = 0.05
MODEL = "deepseek-flash"
VERSION = "DeepSeek-V4.1-Flash-1214"
TOPICS = ("Foundation", "Errors", "Collections", "Concurrency")
OBJECTIVES = (
    "Resolve a decoded ID via JSONDecoder.userInfo with supplied registry and Decodable type. Distinguish absent registry vs unknown ID.",
    "Validate a crop on supplied canvas and request types. Reject stale revision after resize even if rectangle fits. Specify bounds, error precedence and overflow safety.",
    "Report orphan reservations while preserving supplied slot order and separately preserving order of unknown reservation IDs. Specify duplicate handling.",
    "Restore a nested @TaskLocal override after a throwing async operation. Test nested visibility and restoration on throw with deterministic observations.",
    "Clip a supplied IndexSet selection to a window. Emit maximal half-open runs, preserving gaps. Test both edges and empty overlap.",
    "Validate a typed sensor reading. Distinguish missing calibration from out-of-range readings and define error precedence if both apply.",
    "Resolve mutually exclusive typed flags with a supplied precedence table independently of input order. Specify ties and missing entries.",
    "Honor cancellation before the first actor side effect. Use withUnsafeCurrentTask to cancel current task in the FINAL case only, after an uncancelled control. Check counter.",
    "Encode typed sparse tile coordinates as nested dynamic JSON keys by row then column. Reject duplicates. Compare decoded structures ignoring key order.",
    "Flatten a supplied nested Result preserving transport vs domain failures with equal-looking payloads. Test success and each failure origin.",
    "Paginate typed events keeping contiguous groups intact. Define oversized-group rule and invalid page size. Test exact boundaries.",
    "Classify bounded AsyncStream yields with no competing reader. Distinguish accepted, dropped (which element), and post-finish yields.",
)
RULES = """Swift 6.4 Linux, Swift 5 language mode, Foundation imported. Return one JSON object only.
body: string containing ONLY the inner Swift function body, no outer braces or helpers.
cases: array of 3-5 different Swift strings. Each runs in its own top-level do block, calls the function and ends with a separate single-line assert(condition). Cover normal, edge and failure behavior. Bind await and try results BEFORE asserts. No test helpers. No imports, comments, print, exit, files, clocks, network, detached or spawned tasks, sleeps, traps or markdown. Use deterministic values and real assertions."""
AUTHOR = """Design one fresh small supplied-context task. Also include these JSON string fields:
task: complete behavioral contract with bounds, ordering and errors, no solution or declaration instructions.
context: complete supplied Swift data declarations only, no target implementation. Use internal visibility.
signature: exact single-line func signature without braces, using a supplied non-error type. Only this global function is missing.
wrong: inner body of a plausible compiling incorrect implementation violating a tested behavior, no traps.
Objective: """
BLIND = """Independently implement this contract and independently derive executable tests. Return body and cases only. If ambiguous return {"ambiguous":true}. Contract: """


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def slot(i):
    return dict(id=f"ctx1214_{i+1:02}", topic=TOPICS[i%4], objective=OBJECTIVES[i])


def messages(i, c=None):
    prompt = AUTHOR+OBJECTIVES[i] if c is None else BLIND+json.dumps(c)
    return [dict(role="system", content=RULES), dict(role="user", content=prompt)]


def ensure(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def write(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())


def read(path):
    return json.loads(path.read_text())


def stop(rows):
    n = len(rows)
    reviews = [r for r in rows if "pair" in r]
    topics = {r["topic"] for r in reviews if r.get("accepted")}
    if any(r["status"] == "budget" for r in rows):
        return "budget"
    if n and n%4 == 0 and sum(r["status"] == "duplicate" for r in rows)*10 > n:
        return "duplicate_limit"
    if len(reviews) >= 6:
        return "review_limit"
    if n >= 8 and not topics:
        return "zero_gain"
    if n == 12:
        return "complete"
    if len(topics)+min(12-n, 6-len(reviews)) < 3:
        return "unreachable"
    return ""


def reconcile(rows, logs, ledger):
    costs = []
    totals = dict(cache_hit_tokens=0, cache_miss_tokens=0, completion_tokens=0)
    ensure(len(rows) <= 12, "attempts")
    for i, r in enumerate(rows):
        ensure(all(r[k] == v for k, v in slot(i).items()), "journal order")
        if "pair" in r:
            s, rl = r["pair"]
            ensure(s["id"] == rl["id"] == r["id"] and s["family_id"] == rl["family_id"] == "fam_"+r["id"]
                   and s["user"] == rl["user"] and not checks.builder.check_schema([s],[rl]), "pair")
        calls = r["calls"]
        ensure((r["status"] == "review") == ("pair" in r), "review state")
        if "pair" in r:
            ensure(len(calls) == 2, "missing blind call")
            author = json.loads(calls[0]["reply"])
            c = checks.contract(author)
            solution, tests, _ = checks.materialize(c, author)
            ensure(c == r["contract"] and r["pair"] == checks.views(r["id"], c, solution, tests),
                   "pair content")
        ensure(1 <= len(calls) <= 2 or (not calls and r["status"] == "budget"), "calls")
        for j, call in enumerate(calls):
            log = logs[len(costs)]
            role = ("author","blind")[j]
            prompt = messages(i, checks.contract(json.loads(calls[0]["reply"])) if j else None)
            ensure(log["seed_id"] == log["root_id"] == r["id"] and log["role"] == role
                   and log["attempt"] == 1 and log["model"] == MODEL and log["status"] == "ok"
                   and call["prompt_sha"] == digest(prompt) and call["output_sha"] == digest(call["reply"])
                   and call["version"] == VERSION, "call binding")
            for k in totals:
                ensure(log[k] == call["usage"][k], "usage")
                totals[k] += log[k]
            _, hit, miss, comp = api.validate_raw_usage(
                dict(call["usage"], prompt_cache_hit_tokens=log["cache_hit_tokens"],
                     prompt_cache_miss_tokens=log["cache_miss_tokens"]), messages=prompt, max_tokens=LIMITS[j])
            cost = api.estimate_cost_usd(MODEL, hit, miss, comp, is_off_peak=log["is_off_peak"])
            ensure(cost == call["usage"]["cost_usd"] and round(cost,8) == log["cost_usd"]
                   and cost <= call["reserve"] and sum(costs)+call["reserve"] <= CAP, "charge")
            costs.append(cost)
    ensure(len(costs) == len(logs) == ledger["calls"] and ledger["max_budget_usd"] == CAP
           and all(ledger[k] == v for k,v in totals.items())
           and math.isclose(sum(costs), ledger["usd_spent_exact"], abs_tol=1e-12, rel_tol=0)
           and sum(costs) <= CAP, "ledger")


LIMITS = (2000, 1500)


class Exhausted(Exception):
    pass


def ask(client, row, i, c=None):
    j = int(c is not None)
    prompt = messages(i, c)
    reserve = api.estimate_worst_case_request_cost_usd(MODEL, prompt, LIMITS[j], is_off_peak=False)
    if client.usage.usd_spent + reserve > CAP:
        raise Exhausted
    role = ("author", "blind")[j]
    write(OUT/f"{row['id']}_{role}.json", dict(prompt=prompt, reserve=reserve, version=VERSION))
    ensure(api.is_off_peak_utc(margin_minutes=0)[0] == api.is_off_peak_utc(margin_minutes=5)[0],
           "pricing transition")
    reply, usage = client.chat(model=MODEL, messages=prompt, temperature=0.55 if not j else 0.2,
                               max_tokens=LIMITS[j], thinking=False, retries=1, role=role,
                               seed_id=row["id"], root_id=row["id"])
    entry = dict(prompt_sha=digest(prompt), output_sha=digest(reply), reply=reply,
                 usage=usage, reserve=reserve, version=VERSION)
    row["calls"].append(entry)
    write(OUT/f"{row['id']}_{role}_receipt.json", entry)
    ensure(usage["cost_usd"] <= reserve, "reservation")
    try:
        return json.loads(reply)
    except json.JSONDecodeError:
        raise checks.Reject("invalid JSON") from None


def attempt(client, row, i, index, tok, pool):
    a = ask(client, row, i)
    c = checks.contract(a)
    row["contract"] = c
    sol, tests, flags = checks.materialize(c, a)
    wrong, _, _ = checks.materialize(c, dict(body=a.get("wrong"), cases=a["cases"]))
    pair = checks.views(row["id"], c, sol, tests)
    row["tokens"] = checks.screen_pair(pair, index, tok)
    checks.run_cases(pool, c["context"], sol, a["cases"])
    stub = c["signature"]
    for mode, ctrl in (("stub", stub), ("wrong", wrong)):
        checks.run_cases(pool, c["context"], ctrl, a["cases"], control=mode)
    b = ask(client, row, i, c)
    ref, other, risks = checks.materialize(c, b)
    checks.require(other != tests, "identical blind suite")
    checks.screen_pair(checks.views(row["id"], c, ref, other), index, tok)
    for impl, suite in [(sol,b), (ref,a), (ref,b)]:
        checks.run_cases(pool, c["context"], impl, suite["cases"])
    for mode, ctrl in (("stub", stub), ("wrong", wrong)):
        checks.run_cases(pool, c["context"], ctrl, b["cases"], control=mode)
    row.update(status="review", pair=pair, flags=flags+risks, counts=[len(a["cases"]),len(b["cases"])])


def verify(rows):
    logs = checks.builder.read_jsonl(OUT/"calls.jsonl")
    reconcile(rows, logs, read(OUT/"ledger.json"))
    for r in rows:
        ensure(read(OUT/f"{r['id']}.json") == {k:v for k,v in r.items() if k != "accepted"}, "state mismatch")
        for j, entry in enumerate(r["calls"]):
            role = ("author","blind")[j]
            path = OUT/f"{r['id']}_{role}.json"
            req = read(path)
            ensure(digest(req["prompt"]) == entry["prompt_sha"] and req["reserve"] == entry["reserve"]
                   and read(path.with_name(path.stem+"_receipt.json")) == entry, "receipt")


def prior(wave):
    ensure(not (OUT/"STOP").exists() and not (OUT/"active").exists(), "stopped or in-flight")
    rows = []
    for w in range(1,wave):
        group = read(OUT/f"wave{w}.json")
        ensure(len(group) == 4 and not stop(rows), "wave boundary")
        review = read(OUT/f"review{w}.json")
        ensure(review["sha"] == digest(group), "review binding")
        for r in group:
            if "pair" in r:
                r["accepted"] = review["decisions"][r["id"]]["accepted"]
        rows.extend(group)
    if rows:
        verify(rows)
    else:
        ensure(not any(p.name != "lock" for p in OUT.iterdir()), "nonempty namespace")
    ensure(not list(OUT.glob("ctx1214_"+f"{4*(wave-1)+1:02}*.json")), "prior request")
    ensure(not stop(rows) and not (OUT/f"wave{wave}.json").exists(), "terminal")
    return rows


def launch(wave):
    rows = prior(wave)
    ensure(len(set(OBJECTIVES)) == 12 and digest(OBJECTIVES) == 'c531af3a6049413ab5d85d286eb4066405f585bedf265bfcddaeea48ef04740b', "objective roster")
    ensure(api.OFF_PEAK_PRICING_PER_1M[MODEL] == (0.003,0.15,0.6), "pricing")
    prev = read(checks.ROOT/"batch9/r4_batch9_stop.json")
    ensure(prev["stop_reason"] == "duplicate_limit" and prev["cumulative_usd"] == 2.106333146
           and prev["cumulative_usd"]+CAP <= prev["ceiling_usd"], "prior ceiling")
    tok = checks.builder.load_tokenizer()
    index = checks.history()
    for r in rows:
        for view in r.get("pair", []):
            index.add_record(view, label=r["id"])
    with checks.CompilePool(1, image=checks.IMAGE) as pool:
        client = api.DeepSeekClient(max_budget_usd=CAP, off_peak_only=False, margin_minutes=0,
                                    budget_state_path=OUT/"ledger.json",call_log_path=OUT/"calls.jsonl")
        write(OUT/"active", wave)
        group = []
        for i in range(len(rows), 4*wave):
            row = dict(slot(i), calls=[])
            try:
                attempt(client, row, i, index, tok, pool)
            except Exhausted:
                row["status"] = "budget"
            except checks.Reject as exc:
                row.update(status="duplicate" if str(exc).startswith("duplicate ") else "rejected", reason=str(exc))
            group.append(row)
            for view in row.get("pair", []):
                index.add_record(view, label=row["id"])
            write(OUT/f"{row['id']}.json", row)
            verify(rows+group)
            print(row["id"],row["status"],row.get("reason",""),client.usage.usd_spent,flush=True)
            if row["status"] == "budget" or sum("pair" in r for r in rows+group) >= 6:
                break
        write(OUT/f"wave{wave}.json", group)
        (OUT/"active").unlink()


def review(wave, decisions):
    rows = []
    ensure(not (OUT/"active").exists() and not (OUT/"STOP").exists(), "blocked")
    for w in range(1,wave+1):
        group = read(OUT/f"wave{w}.json")
        if w < wave:
            old = read(OUT/f"review{w}.json")
            ensure(old["sha"] == digest(group), "old review")
            for r in group:
                if "pair" in r:
                    r["accepted"] = old["decisions"][r["id"]]["accepted"]
        rows.extend(group)
    verify(rows)
    ensure(set(decisions) == {r["id"] for r in group if "pair" in r}, "review coverage")
    sha = digest(group)
    for r in group:
        if "pair" in r:
            d = decisions[r["id"]]
            ensure(type(d["accepted"]) is bool and d["reason"].strip(), "review decision")
            r["accepted"] = d["accepted"]
    write(OUT/f"review{wave}.json", dict(sha=sha, decisions=decisions))
    reason = stop(rows)
    if reason:
        write(OUT/"STOP", reason)
    print(reason or "wave reviewed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("wave", type=int, choices=(1,2,3))
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--dispatch", action="store_true")
    action.add_argument("--review-json")
    args = p.parse_args()
    OUT.mkdir(exist_ok=True)
    with (OUT/"lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.dispatch:
            launch(args.wave)
        else:
            review(args.wave, json.loads(args.review_json))
