"""The last cleaning of the Round 6 source (configs/round6_final_cleaning.json). The judge itself is frozen: both steps come
unchanged from scripts/round6_judge.py and scripts/round6_judge_pairs.py.

    uv run --offline --no-sync python -m scripts.round6_final pool
    uv run --offline --no-sync python -m scripts.round6_final one --rows A B      # paid, off-peak only
    uv run --offline --no-sync --with torch --with transformers python -m scripts.round6_final lists --rows A B    # local
    uv run --offline --no-sync python -m scripts.round6_final two --rows A B      # paid
    uv run --offline --no-sync python -m scripts.round6_final left --rows A B

`--rows A B` is a slice of the shuffled pool. Every slice has its own files. Both paid steps share one budget.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from math import comb

from data_gen.dedup import file_sha256
from data_gen.round6_source import read_jsonl, write_private
from scripts import round6_judge as rj
from scripts import round6_judge_pairs as jp

CONFIG = rj.REPO / "configs/round6_final_cleaning.json"
OUT = rj.REPO / "data/synth/round6/final"
SEED, BY_TEXT = 45, 10
FROZEN = {"step_one": "3d5b2759d393f7de273ff49cb93e99b08a1659a4711cafacec816d771ac7e536",
          "step_two": "9e7147468d2d13160fc931e9fb5de28bd2cefc2b9f8affbd5d39d9be7c6bf1dd"}


def pool(rows: list[dict], read: set[str], labelled: set[str]) -> list[str]:
    ids = sorted(r["id"] for r in rows if r["id"] not in read and r["id"] not in labelled)
    return random.Random(SEED).sample(ids, len(ids))


def survivors(order: list[str], one: dict[str, list], two: dict[str, list | None]) -> tuple[list[str], dict[str, int]]:
    """Rows that both steps could read and that step two gave neither same nor variant, in the shuffled order."""
    why = {i: "unreadable" if i not in one or two.get(i) is None else "flagged" if any(g != "different" for _, g in two[i]) else "" for i in order}
    return [i for i in order if not why[i]], dict(Counter(w for w in why.values() if w))


def audit_list(judged: list[str], by_text: list[str]) -> list[str]:
    return sorted({*judged, *by_text})


def gate(read: int, found: int) -> str:
    if found >= 5 or (read <= 300 and found >= 3):
        return "stop"
    return "pass" if read >= 1000 else "go on"


def upper_left(total: int, read: int, found: int) -> int:
    """Exact one-sided 95% upper limit of the matches still in the pool, without those found."""
    chance = lambda k: sum(comb(k, i) * comb(total - k, read - i) for i in range(found + 1)) / comb(total, read)
    k = found
    while chance(k + 1) > 0.05:
        k += 1
    return k - found


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["pool", "one", "lists", "two", "left"])
    ap.add_argument("--rows", type=int, nargs=2, metavar=("A", "B"))
    a = ap.parse_args()
    data = read_jsonl(rj.BUILD / "clean2/new.jsonl")
    if a.step == "pool":
        read = {i for f in ("clean/sample.json", "clean2/sample.json") for i in json.loads((rj.BUILD / f).read_text())}
        labelled = {x["id"] for n in ("new", "repair", *rj.RANDOM_CHECKS) for x in read_jsonl(rj.BUILD / f"labels/{n}.jsonl")}
        write_private(OUT / "pool.json", text := json.dumps(pool(data, read, labelled)) + "\n")
        print(len(json.loads(text)), "rows, sha256", hashlib.sha256(text.encode()).hexdigest())
        return
    order = json.loads((OUT / "pool.json").read_text())[slice(*a.rows)]
    by_id, name = {r["id"]: r for r in data}, f"{a.rows[0]}_{a.rows[1]}"
    rows, tasks = [by_id[i] for i in order], rj.benchmarks()
    first, lists, second = OUT / f"one_{name}.jsonl", OUT / f"lists_{name}.json", OUT / f"two_{name}.jsonl"
    system = rj.INSTRUCTIONS + "\n".join(line for _, line in tasks.values())
    if {"step_one": hashlib.sha256(system.encode()).hexdigest(), "step_two": hashlib.sha256(jp.INSTRUCTIONS.encode()).hexdigest()} != FROZEN:
        raise SystemExit("the frozen judge prompts changed")
    if a.step == "lists":
        saved, codes = read_jsonl(first), list(tasks)
        named, said = {i: [c for c, _ in v] for s in saved for i, v in s["found"].items()}, jp.summaries(saved)
        bench = jp._embed([line.split(" ", 1)[1][:600] for _, line in tasks.values()])
        near = lambda texts, n: [[codes[j] for j in js] for js in (jp._embed(texts) @ bench.T).topk(n).indices.tolist()]
        by_said, by_text = near([said[i] or "none" for i in order], jp.NEAREST), near([rj.user_prompt([r])[4:] for r in rows], BY_TEXT)
        write_private(lists, json.dumps({i: {"judge": jp.short_list(named.get(i, []), x), "text": y} for i, x, y in zip(order, by_said, by_text)}) + "\n")
    elif a.step == "left":
        one = {i: v for s in read_jsonl(first) for i, v in s["found"].items()}
        left, why = survivors(order, one, {s["id"]: s["found"] for s in read_jsonl(second)})
        write_private(OUT / f"left_{name}.json", text := json.dumps(left) + "\n")
        print(len(order), "judged,", len(left), "left,", why, hashlib.sha256(text.encode()).hexdigest())
    else:
        client = rj.Client(max_budget_usd=json.loads(CONFIG.read_text())["cost"]["judge_usd_cap"], budget_state_path=OUT / "usage.json",
                           call_log_path=OUT / "calls.jsonl")
        if a.step == "one":
            why = rj.ask(rows, system, set(tasks), first, client, workers=4)
        else:
            short = {i: x["judge"] for i, x in json.loads(lists.read_text()).items()}
            why = jp.ask(rows, short, {c: jp.brief(line) for c, (_, line) in tasks.items()}, second, client, workers=12)
        print(json.dumps({"step": a.step, "stopped": why, "usage": client.usage.to_dict(),
                          "code_sha256": [file_sha256(rj.REPO / f"scripts/{f}.py") for f in ("round6_final", "round6_judge", "round6_judge_pairs")]}))


if __name__ == "__main__":
    main()
