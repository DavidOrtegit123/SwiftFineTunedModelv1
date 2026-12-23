"""Trial of DeepSeek as the judge that finds benchmark tasks in the new training rows (configs/round6_judge_trial.json).

    uv run --offline --no-sync python -m scripts.round6_judge draw
    uv run --offline --no-sync python -m scripts.round6_judge try       # paid, off-peak only, first 180 rows
    uv run --offline --no-sync python -m scripts.round6_judge test      # paid, once, with the prompt frozen
    uv run --offline --no-sync python -m scripts.round6_judge score --part {try,test}

It sends the public benchmark list and the text of rows from a public dataset. No label, id, answer or private test is sent.
The judge only names matching tasks. It writes no training data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from data_gen import round6_overlap as ov
from data_gen.dedup import file_sha256
from data_gen.round6_source import read_jsonl, write_private
from scripts.round6_build import OUT as BUILD, batch_dirs
from scripts.round6_pilot import Client

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "configs/round6_judge_trial.json"
OUT = REPO / "data/synth/round6/judge_trial"
SEED, PER_CALL, MAX_TOKENS, MODEL = 44, 10, 1600, "deepseek-flash"
SIZES = {"try": {"same": 20, "variant": 60, "none": 100}, "test": {"same": 80, "variant": 240, "none": 464}}
RANDOM_CHECKS = ("sample", "sample2")  # label files of the two 300-row checks

INSTRUCTIONS = """You compare programming tasks. Below is a list of benchmark tasks, one per line, each with a code such as H7, M94 or S3.
You then get numbered tasks. For each one, decide whether it asks for the same thing as a benchmark task.

- same: a correct answer to one is a correct answer to the other. Ignore the story, the names, the output format, letter case, whether the data comes as an array, a set, a dictionary, tuples or text, and limits on how to write it, such as "recursively", "without loops", "in O(n)" or "with threads".
- variant: the same core problem with one changed boundary, direction or rule. For example largest instead of smallest, first n instead of up to n, the inverse operation, a fixed value instead of a parameter, or an extra filter or step.
- related: a similar topic, but a different problem.
- no: not similar.

First strip the story and find the core operation. A long task about a shop, a game or a sensor is often a one-line benchmark task in disguise. Then search the whole list for that operation, not for similar words, and always name the five closest benchmark tasks with a grade for each. Very simple tasks, such as the sum of an array or the smaller of two numbers, are in the list too. If you are unsure between variant and related, say variant.

Answer with exactly one line per task and nothing else:
[number] core operation in at most 12 words | CODE grade, CODE grade, CODE grade, CODE grade, CODE grade

Benchmark tasks:
"""


def _plain(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"https?://\S+|```(?:swift)?|///", " ", text)).strip()


def benchmark_line(code: str, key: str, prompt: str, tests: str) -> str:
    """One line: code, name, description, signature, and the first assertion if the description shows no example."""
    name = re.sub(r"^(?:HumanEval|mbpp|swifteval)_\d+_?", "", key)
    line = _plain(prompt).removesuffix("{").strip()[:450]
    shown = re.search(r"(?m)^assert\((.*)\)\s*$", tests)
    if shown and ">>>" not in line:
        line += " | " + _plain(shown.group(1))[:180]
    return f"{code} {name + ': ' if name else ''}{line}"


def benchmarks() -> dict[str, tuple[str, str]]:
    """code -> (benchmark task, line for the prompt), always in the same order."""
    tests, out = {k: p["tests"] for k, p in ov._public().items()}, {}
    for key, prompt in ov.public_descriptions().items():
        kind, number = key.split("_")[:2]
        code = {"HumanEval": "H", "mbpp": "M", "swifteval": "S"}[kind] + number
        if code in out:
            raise ValueError(f"two benchmark tasks share the code {code}")
        out[code] = (key, benchmark_line(code, key, prompt, tests.get(key, "")))
    return out


def user_prompt(rows: list[dict]) -> str:
    around = r"^(?:Write Swift code for the following task\.|Complete the following Swift function\.)\s*(?:Task:\s*)?|\s*Return only the complete Swift.*$"
    text = lambda r: re.sub(around, "", _plain(r["user"]))
    return "\n".join(f"[{n}] {r['name']}: {text(r)[:1200]}" for n, r in enumerate(rows, 1))


def split(labels: list[dict], unrelated: list[str]) -> dict[str, dict[str, dict]]:
    """Rows to try the prompt on and rows for the one test. Same-task rows found only by the random checks go to the test."""
    pools = {"same": [x for x in labels if x["label"] == "same"], "variant": [x for x in labels if x["label"] == "variant"],
             "none": [{"id": i, "benchmark": None, "label": "none", "from": "check"} for i in unrelated]}
    parts = {"try": {}, "test": {}}
    for kind, pool in pools.items():
        pool = random.Random(SEED).sample(sorted(pool, key=lambda x: x["id"]), len(pool))
        pool.sort(key=lambda x: kind == "same" and x["from"] in RANDOM_CHECKS)  # last, so never in the first part
        n = SIZES["try"][kind]
        rest = pool[n:] if kind != "same" else pool[n:][::-1]
        for part, rows in (("try", pool[:n]), ("test", rest[:SIZES["test"][kind]])):
            if len(rows) != SIZES[part][kind]:
                raise SystemExit(f"{len(rows)} {kind} rows for {part}, {SIZES[part][kind]} needed")
            for x in rows:
                parts[part][x["id"]] = {"label": kind, "benchmark": x["benchmark"], "from": x["from"],
                                        "hard": kind == "same" and x["from"] in RANDOM_CHECKS}
    return {p: dict(sorted(rows.items())) for p, rows in parts.items()}


def parse(reply: str, n: int, codes: set[str]) -> dict[int, list[tuple[str, str]]]:
    """Task number -> named codes with their grade ([] for none). A line that is missing, repeated or not readable gives no entry."""
    lines = re.findall(r"(?m)^\s*\[(\d+)\](.*)$", reply)
    seen, out = Counter(int(k) for k, _ in lines), {}
    for k, rest in lines:
        k, last = int(k), rest.rsplit("|", 1)[-1].strip().rstrip(".")
        if "|" not in rest or seen[k] > 1 or not 1 <= k <= n:
            continue
        named = [m for m in re.findall(r"\b([HMS]\d+)\s+(same|variant|related|no)\b", last) if m[0] in codes]
        if named or re.fullmatch(r"none|no(?:, *no)*", last.lower()):
            out[k] = named
    return out


def ask(rows: list[dict], system: str, codes: set[str], path: Path, client, workers: int = 2) -> str | None:
    """Sends the rows ten at a time in seeded order and appends each reply. A restart asks only for calls that are missing.
    Returns why it stopped early, or None."""
    done = {i for a in (read_jsonl(path) if path.exists() else []) for i in a["ids"]}
    order = random.Random(SEED).sample(sorted(rows, key=lambda r: r["id"]), len(rows))
    calls = [c for k in range(0, len(order), PER_CALL) if (c := order[k:k + PER_CALL])[0]["id"] not in done]
    lock, stop = threading.Lock(), []

    def one(call: list[dict]) -> None:
        if stop:
            return
        try:
            reply, usage = client.chat(model=MODEL, temperature=0.0, max_tokens=MAX_TOKENS, role="round6_judge", seed_id=call[0]["id"],
                                       messages=[{"role": "system", "content": system}, {"role": "user", "content": user_prompt(call)}])
        except Exception as e:  # the cap, peak hours, a broken bill or four failed transports: stop and report
            stop.append(f"{type(e).__name__}: {e}")
            return
        found = {call[k - 1]["id"]: v for k, v in parse(reply, len(call), codes).items()}
        with lock, open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"ids": [r["id"] for r in call], "found": found, "reply": reply, **usage}, ensure_ascii=False) + "\n")

    if calls:
        one(calls[0])  # alone, so the long benchmark list is in the cache for the others
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, calls[1:]))
    return stop[0] if stop else None


def score(truth: dict[str, dict], found: dict[str, list], usd: float, rows: int, limit: float = 1.70) -> dict:
    """The five pass marks of the plan. `found` holds benchmark task names. A row without an answer counts as not flagged."""
    of = lambda label: [i for i, t in truth.items() if t["label"] == label]
    hits = {i: [k for k, grade in named if grade in ("same", "variant")] for i, named in found.items()}
    flagged = lambda ids: sum(bool(hits.get(i)) for i in ids)
    right = lambda ids: sum(truth[i]["benchmark"] in hits.get(i, []) for i in ids)
    same, variant, none = of("same"), of("variant"), of("none")
    hard, cost = [i for i in same if truth[i]["hard"]], round(usd / len(truth) * rows, 4)
    marks = {"same_flagged": 10 * flagged(same) >= 9 * len(same), "same_right_task": 10 * right(same) >= 8 * len(same),
             "hard_same_flagged": flagged(hard) >= len(hard) - 1, "false_alarms": 10 * flagged(none) <= len(none), "full_run_cost": cost <= limit}
    where = {w: f"{flagged(ids)}/{len(ids)}" for w in sorted({truth[i]["from"] for i in same})
             if (ids := [i for i in same if truth[i]["from"] == w])}
    return {"pass": all(marks.values()), "marks": marks, "same": len(same), "same_flagged": flagged(same), "same_right_task": right(same),
            "same_right_task_named_with_any_grade": sum(truth[i]["benchmark"] in [k for k, _ in found.get(i, [])] for i in same),
            "same_right_task_named_first": sum([k for k, _ in found.get(i, [])][:1] == [truth[i]["benchmark"]] for i in same),
            "hard": len(hard), "hard_same_flagged": flagged(hard), "same_flagged_by_label_source": where,
            "variants": len(variant), "variants_flagged": flagged(variant), "variants_right_task": right(variant),
            "unrelated": len(none), "false_alarms": flagged(none), "no_answer": sum(i not in found for i in truth),
            "usd": round(usd, 4), "full_run_usd": cost}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["draw", "try", "test", "score"])
    ap.add_argument("--part", choices=["try", "test"], default="test")
    ap.add_argument("--version", type=int, default=1, help="prompt version, for the answer file of `try`")
    a = ap.parse_args()
    if a.step == "draw":
        labels = [{**x, "from": n} for n in ("new", "repair", *RANDOM_CHECKS) for x in read_jsonl(BUILD / f"labels/{n}.jsonl")
                  if x["label"] in ("same", "variant")]
        named = {x["id"] for x in labels}
        read = [i for f in ("clean/sample.json", "clean2/sample.json") for i in json.loads((BUILD / f).read_text())]
        parts = split(labels, [i for i in read if i not in named])
        write_private(OUT / "parts.json", text := json.dumps(parts, indent=0) + "\n")
        print(json.dumps({p: Counter(t["label"] for t in rows.values()) for p, rows in parts.items()}), hashlib.sha256(text.encode()).hexdigest())
        return
    part = a.part if a.step == "score" else a.step
    truth, tasks = json.loads((OUT / "parts.json").read_text())[part], benchmarks()
    path = OUT / (f"try_v{a.version}.jsonl" if part == "try" else "test.jsonl")
    if a.step == "score":
        saved = read_jsonl(path)
        found = {i: [(tasks[c][0], word) for c, word in v] for s in saved for i, v in s["found"].items()}
        print(json.dumps(score(truth, found, sum(s["cost_usd"] for s in saved), len(read_jsonl(BUILD / "clean2/new.jsonl"))), indent=1))
        return
    system = INSTRUCTIONS + "\n".join(line for _, line in tasks.values())
    rows = [r for d in batch_dirs() for r in read_jsonl(d / "kept.jsonl") if r["id"] in truth]
    if len(rows) != len(truth):
        raise SystemExit(f"{len(rows)} of {len(truth)} rows found")
    cap = json.loads(CONFIG.read_text())["cost"]["usd_cap"]
    client = Client(max_budget_usd=cap, budget_state_path=OUT / "usage.json", call_log_path=OUT / "calls.jsonl")
    why = ask(rows, system, set(tasks), path, client)
    print(json.dumps({"calls": len(read_jsonl(path)) if path.exists() else 0, "stopped": why, "usage": client.usage.to_dict(),
                      "prompt_sha256": hashlib.sha256(system.encode()).hexdigest(), "code_sha256": file_sha256(Path(__file__))}))


if __name__ == "__main__":
    main()
