"""Round 6 data pilot (configs/round6_step2_pilot.json): the same 200 tasks written in Swift from the training prompt
alone (A) and with the source's Python answer added (B).

    python -m scripts.round6_pilot draw      # 200 tasks, seed 42
    python -m scripts.round6_pilot send      # paid: up to 400 DeepSeek calls, $0.30 cap, off-peak only
    python -m scripts.round6_pilot check     # compile and run the tests in the no-network Docker sandbox
    python -m scripts.round6_pilot screen    # overlap, duplicate and token checks on the answers that pass
    python -m scripts.round6_pilot extra     # where both arms pass: compare them on new inputs
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
import re
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from data_gen.deepseek_client import DeepSeekClient
from data_gen.round6_source import (
    FROZEN_CODE, REPO, ROUND5, as_row, detector_flags, public_flags, read_jsonl, unique_rows, write_private)
from data_gen.dedup import file_sha256
from data_gen.py_to_swift import translate
from eval.benchmarks import (
    ANY_FENCE_RE, FUNC_DECL_RE, SYSTEM_PROMPT, code_mentions_marker, extract_code, marker_passed, new_pass_marker)
from eval.sandbox import CompilePool, cleanup_job, run_binary
from scripts.colab_phase1_data import assemble_unit_test_swift

CONFIG = REPO / "configs/round6_step2_pilot.json"
OUT = REPO / "data/synth/round6/pilot"
SOURCE_ROWS = REPO / "data/synth/round6/source/score1.jsonl"
ARMS, RUNS, EXTRA_INPUTS, RUN_TIMEOUT_S = "AB", 10, 20, 10
PYTHON_NOTE = "A correct Python solution to the same task, for reference. Write the same behavior in natural Swift:"
SHOW = '''func __show(_ x: Any) -> String {
    if let d = x as? Double { return String(format: "%.9g", d) }
    if let s = x as? String { return String(reflecting: s) }
    let m = Mirror(reflecting: x)
    let items = m.children.map { $0.value }
    switch m.displayStyle {
    case .optional: return items.first.map(__show) ?? "nil"
    case .collection: return "[" + items.map(__show).joined(separator: ", ") + "]"
    case .set: return "{" + items.map(__show).sorted().joined(separator: ", ") + "}"
    case .tuple: return "(" + items.map(__show).joined(separator: ", ") + ")"
    case .dictionary:
        return "{" + items.map { Mirror(reflecting: $0).children.map { __show($0.value) }.joined(separator: ": ") }
            .sorted().joined(separator: ", ") + "}"
    default: return String(describing: x)
    }
}'''


class Client(DeepSeekClient):
    def _headers(self) -> dict[str, str]:
        return {**super()._headers(), "User-Agent": "python-client/1.0"}


def draw(pool: list[dict]) -> list[dict]:
    if len(pool) < 200:
        raise SystemExit(f"only {len(pool)} tasks left after the filters, 200 needed")
    return random.Random(42).sample(pool, 200)


# ---------------------------------------------------------------- teacher

def messages(task: dict, arm: str) -> list[dict[str, str]]:
    user = task["user"]
    if arm == "B":
        user += f"\n\n{PYTHON_NOTE}\n```python\n{task['python']}\n```"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def send(tasks: list[dict], path: Path, client, workers: int = 8) -> str | None:
    """One answer per task and arm, appended as it arrives. A restart asks only for what is missing. Returns why it
    stopped early, or None."""
    done = {(r["id"], r["arm"]) for r in (read_jsonl(path) if path.exists() else [])}
    lock, stop = threading.Lock(), []

    def one(task: dict) -> None:
        for arm in ARMS:
            if stop or (task["id"], arm) in done:
                continue
            try:
                reply, usage = client.chat(model="deepseek-flash", messages=messages(task, arm), temperature=0.2,
                                           max_tokens=1600, role=f"round6_pilot_{arm}", seed_id=task["id"])
            except Exception as e:  # the cap, peak hours, a broken bill or four failed transports: stop and report
                stop.append(f"{type(e).__name__}: {e}")
                return
            with lock, open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"id": task["id"], "arm": arm, "reply": reply, **usage}, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, tasks))
    return stop[0] if stop else None


# ---------------------------------------------------------------- sandbox

def check_answer(pool, task: dict, reply: str, run=run_binary) -> dict:
    """Compile with the translated tests, then 10 runs. The first failure names the status."""
    code = extract_code(reply)
    if code_mentions_marker(code):
        return {"status": "marker"}
    if not FUNC_DECL_RE.search(code):
        return {"status": "no_code"}
    marker = new_pass_marker("__SWIFT_UNIT_PASS")
    built = pool.compile(assemble_unit_test_swift(code, task["tests"], marker=marker))
    try:
        if not built.ok:
            return {"status": "compile_timeout" if built.timed_out else "compile_error", "detail": built.stderr[:1500]}
        for i in range(RUNS):
            r = run(built.job_dir, image=pool.image, run_timeout_s=RUN_TIMEOUT_S)
            if r.status == "ok" and marker_passed(r.stdout, marker):
                continue
            kind = ("timeout" if r.status == "timeout" else
                    "wrong_result" if "Assertion failed" in r.stderr else "crash")
            return {"status": "unstable" if i else kind, "detail": r.stderr[:600]}
        return {"status": "pass"}
    finally:
        cleanup_job(built.job_dir)


def probe(pool, code: str, calls: list[str]) -> str:
    """What `code` returns for each call, one `index=value` line each, up to the first crash."""
    lines = [f'print("{i}=" + __show({c})); fflush(nil)' for i, c in enumerate(calls)]
    built = pool.compile("\n\n".join(["import Foundation", code, SHOW, *lines]) + "\n")
    try:
        if not built.ok:
            return "<does not compile>"
        return run_binary(built.job_dir, image=pool.image, run_timeout_s=RUN_TIMEOUT_S).stdout
    finally:
        cleanup_job(built.job_dir)


def first_difference(a: str, b: str) -> tuple[int, str, str] | None:
    x, y = (dict(re.findall(r"^(\d+)=(.*)$", t, re.M)) for t in (a, b))
    for i in sorted({*x, *y}, key=int):
        if x.get(i) != y.get(i):
            return int(i), x.get(i, "<stopped>"), y.get(i, "<stopped>")
    return None


def _variants(values: list) -> list:
    """New values of the same kind, built only from the values the tests already use."""
    out = []
    for a, b in itertools.permutations(values, 2):
        if isinstance(a, (list, str)) and type(a) is type(b):
            out.append(a + b)
    for a in values:
        if isinstance(a, (list, str)):
            out += [a[::-1], a[:-1]]
        elif isinstance(a, (int, float)) and not isinstance(a, bool):
            out.append(a + 1)
    return out


def extra_calls(source: dict) -> list[str]:
    """Up to 20 calls the tests do not make: the tests' own arguments recombined, then small variants of them."""
    task = translate(ANY_FENCE_RE.search(source["output"]).group(1).strip(), json.loads(source["unit_tests"]))
    rng, cases = random.Random(42), [args for args, _ in task.cases]
    columns = [list({repr(c[i]): c[i] for c in cases}.values()) for i in range(len(task.params))]
    mixed = [tuple(rng.choice(col) for col in columns) for _ in range(200)] if len(columns) > 1 else []
    varied = [(*c[:i], v, *c[i + 1:]) for i, col in enumerate(columns) for v in _variants(col) for c in [rng.choice(cases)]]
    rng.shuffle(varied)
    seen, out = {task.call(c) for c in cases}, []
    for group, room in ((mixed, EXTRA_INPUTS // 2), (varied, EXTRA_INPUTS)):
        for args in group:
            if len(out) < room and (call := task.call(args)) not in seen:
                seen.add(call)
                out.append(call)
    return out


# ---------------------------------------------------------------- screens and totals

def pairs(final: dict[tuple[str, str], str]) -> dict[str, tuple[bool, bool]]:
    ids = [i for i, arm in final if arm == "A" and (i, "B") in final]
    return {i: (final[i, "A"] == "usable", final[i, "B"] == "usable") for i in ids}


def private_ids(rows: list[dict], val: list[dict]) -> set[str]:
    """Rows that match a private test. Only totals are read; which test they match is never looked at."""
    from data_gen.round5_dataset import private_test_matches
    if not rows or not any(private_test_matches(rows, val).values()):
        return set()
    if len(rows) == 1:
        return {rows[0]["id"]}
    half = len(rows) // 2
    return private_ids(rows[:half], val) | private_ids(rows[half:], val)


def screen(tasks: list[dict], replies: dict, checks: dict) -> dict[tuple[str, str], str]:
    """The final status of every answer: `usable` or the first check it failed."""
    from data_gen.round4_dataset_builder import check_schema, real_sft_prefix
    from data_gen.round5_dataset import R4, flagged_ids
    prefix, _ = real_sft_prefix()
    val, corpus, final = read_jsonl(R4 / "sft_val.jsonl"), read_jsonl(ROUND5), dict(checks)
    for arm in ARMS:
        passed = [{**t, "answer": extract_code(replies[t["id"], arm])} for t in tasks
                  if checks.get((t["id"], arm)) == "pass"]
        rows = [as_row(t, t["answer"]) for t in passed]
        if bad := check_schema(rows, []):
            raise SystemExit(f"schema: {bad[:3]}")
        failed = [("public_overlap", set(public_flags(rows)) | detector_flags(rows)),
                  ("private_overlap", private_ids(rows, val)), ("too_long", flagged_ids(prefix(rows)[0]))]
        left = [t for t in passed if not any(t["id"] in ids for _, ids in failed)]
        kept = {t["id"] for t in unique_rows(left, corpus)[0]}
        for t in passed:
            why = next((name for name, ids in failed if t["id"] in ids), None)
            final[t["id"], arm] = why or ("usable" if t["id"] in kept else "duplicate")
    return final


def _keyed(path: Path, value: str) -> dict[tuple[str, str], str]:
    return {(r["id"], r["arm"]): r[value] for r in read_jsonl(path)}


def _table(final: dict) -> dict:
    out = defaultdict(Counter)
    for (_, arm), status in final.items():
        out[arm][status] += 1
    return {arm: dict(c.most_common()) for arm, c in sorted(out.items())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["draw", "send", "check", "screen", "extra"])
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if a.step == "draw":
        frozen = json.loads((OUT / "manifest.json").read_text())
        if frozen["code_sha256"] != {p: file_sha256(REPO / p) for p in FROZEN_CODE}:
            raise SystemExit("the filter or prompt code changed after the pool was written")
        text = "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in draw(read_jsonl(OUT / "unique.jsonl")))
        write_private(OUT / "tasks.jsonl", text)
        print("200 tasks, sha256", hashlib.sha256(text.encode()).hexdigest())
        return
    tasks, answers = read_jsonl(OUT / "tasks.jsonl"), OUT / "answers.jsonl"
    if a.step == "send":
        cap = json.loads(CONFIG.read_text())["cost"]["usd_cap"]
        client = Client(max_budget_usd=cap, budget_state_path=OUT / "usage.json", call_log_path=OUT / "calls.jsonl")
        why = send(tasks, answers, client, workers=16)
        print(json.dumps({"answers": len(read_jsonl(answers)), "stopped": why, "usage": client.usage.to_dict()}))
        return
    replies, path = _keyed(answers, "reply"), OUT / "checks.jsonl"
    by_id, lock = {t["id"]: t for t in tasks}, threading.Lock()
    if a.step == "check":
        done = set(_keyed(path, "status")) if path.exists() else set()
        with CompilePool(workers=3) as pool, ThreadPoolExecutor(a.workers) as threads:
            def one(key: tuple[str, str]) -> None:
                res = check_answer(pool, by_id[key[0]], replies[key])
                with lock, open(path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"id": key[0], "arm": key[1], **res}, ensure_ascii=False) + "\n")
            list(threads.map(one, [k for k in replies if k not in done]))
        print(json.dumps(_table(_keyed(path, "status")), indent=1))
    elif a.step == "screen":
        final = screen(tasks, replies, _keyed(path, "status"))
        write_private(OUT / "final.jsonl", "".join(
            json.dumps({"id": i, "arm": arm, "status": s}) + "\n" for (i, arm), s in final.items()))
        both = pairs(final)
        print(json.dumps({"by_arm": _table(final), "pairs": len(both), "either": sum(map(any, both.values()))}, indent=1))
    else:
        checks = _keyed(path, "status")
        source = {f"r6_{r['id']}": r for r in read_jsonl(SOURCE_ROWS) if f"r6_{r['id']}" in by_id}
        both = [i for i in by_id if checks.get((i, "A")) == checks.get((i, "B")) == "pass"]
        with CompilePool(workers=3) as pool, ThreadPoolExecutor(a.workers) as threads:
            def compare(i: str) -> dict:
                calls = extra_calls(source[i])
                outs = [probe(pool, extract_code(replies[i, arm]), calls) for arm in ARMS] if calls else ["", ""]
                diff = first_difference(*outs)
                return {"id": i, "inputs": len(calls), "compiled": "<does not compile>" not in outs,
                        "call": calls[diff[0]] if diff else None, "diff": diff}
            rows = list(threads.map(compare, both))
        write_private(OUT / "extra.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        print(json.dumps({"both_pass": len(rows), "with_inputs": sum(r["inputs"] > 0 for r in rows),
                          "not_compiled": sum(not r["compiled"] for r in rows),
                          "disagree": sum(r["diff"] is not None for r in rows)}))


if __name__ == "__main__":
    main()
