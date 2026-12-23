"""How many unique clear rows do two source files give, and what does that say about all 50? (configs/round6_second_file.json)

Offline and $0. The overlap check (data_gen/round6_overlap.py) is used as judged: word weights come from the first file.

    uv run --offline --no-sync python -m data_gen.round6_supply --first <dir> --second <dir> --out <file>

Each directory holds prepared.jsonl and behavior.jsonl.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import random
import statistics
from collections import Counter
from pathlib import Path

from data_gen.dedup import CorpusDedupIndex
from data_gen.round6_overlap import _layer, screen, strip_openings
from data_gen.round6_source import ROUND5, _fingerprint, as_row, read_jsonl, write_private

FILES, NEEDED, YIELD, VARIANTS, SEEDS = 50, 5469, 0.80, 0.181, 10


def _prints(rows: list[dict]) -> list:
    return [_fingerprint(r) for r in rows]


def _hits(args) -> list[tuple[int, int]]:
    """(row in `new`, row in `old`) for every near-duplicate pair. The rules compare two rows only, the same in both directions."""
    old, new = args
    index = CorpusDedupIndex()
    for fp in old:
        index.add_fingerprint(fp)
    return [(i, j) for i, fp in enumerate(new) for j, _ in index.find_matches(fp)]


def near_duplicates(rows: list[dict], corpus: list[dict], workers: int = 7) -> dict[str, set[str]]:
    """{row id: ids of its near duplicates} for the rows that do not repeat the corpus. Same rules as unique_rows()."""
    split = lambda xs, n: [xs[i::n] for i in range(n)]
    with concurrent.futures.ProcessPoolExecutor(workers) as pool:
        known, *parts = pool.map(_prints, [corpus, *split([as_row(t, t.get("answer", "")) for t in rows], 14)])
        repeats = pool.map(_hits, [(known, p) for p in parts])
        parts = [[(t["id"], fp) for n, (t, fp) in enumerate(zip(ts, p)) if n not in {i for i, _ in hit}]
                 for ts, p, hit in zip(split(rows, 14), parts, repeats)]
        near = {i: set() for p in parts for i, _ in p}
        blocks = [(a, b) for x, a in enumerate(parts) for b in parts[x:]]
        jobs = [([fp for _, fp in a], [fp for _, fp in b]) for a, b in blocks]
        for (a, b), found in zip(blocks, pool.map(_hits, jobs)):
            for i, j in found:
                if b[i][0] != a[j][0]:
                    near[b[i][0]].add(a[j][0])
                    near[a[j][0]].add(b[i][0])
    return near


def keep(order: list[str], near: dict[str, set[str]]) -> set[str]:
    kept: set[str] = set()
    for i in order:
        if i in near and not near[i] & kept:
            kept.add(i)
    return kept


def count(first: list[dict], second: list[dict], near: dict[str, set[str]], seed: int) -> list[int]:
    """Unique clear rows after a quarter, half and all of `first`, then with all of `second` added."""
    rng = random.Random(seed)
    order = [t["id"] for t in rng.sample(first, len(first)) + rng.sample(second, len(second))]
    kept = keep(order, near)
    return [sum(i in kept for i in order[:n]) for n in (len(first) // 4, len(first) // 2, len(first), len(order))]


def _screen(args) -> dict[str, list[str]]:
    return screen(*args)


def steady(one: float, two: float, files: float) -> float:
    return two * (two / one) ** math.log2(files / 2)


def slowing(n: list[float], files: float) -> float:
    """`n` is the count at a quarter, half, one and two files. The exponent keeps falling at its average rate per doubling."""
    e = [math.log2(b / a) for a, b in zip(n, n[1:])]
    drop, now, total, left = max(0.0, (e[0] - e[-1]) / 2), e[-1], n[-1], math.log2(files / 2)
    while left > 1e-9:
        step, now = min(1.0, left), max(0.0, now - drop)
        total, left = total * 2 ** (now * step), left - step
    return total


def files_needed(project, needed: float) -> int | None:
    return next((f for f in range(2, FILES + 1) if project(f) >= needed), None)


def verdict(lowest: float, slow: float) -> str:
    return ("not_enough", "borderline", "enough")[(lowest >= NEEDED) + (slow >= NEEDED)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--first", type=Path, required=True)
    ap.add_argument("--second", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    weights, files, info = read_jsonl(a.first / "prepared.jsonl"), [], []
    for d in (a.first, a.second):
        rows = read_jsonl(d / "prepared.jsonl")
        behavior = {b["id"]: b for b in read_jsonl(d / "behavior.jsonl")}
        with concurrent.futures.ProcessPoolExecutor(7) as pool:
            jobs = [(rows[i::7], weights, {r["id"]: behavior[r["id"]] for r in rows[i::7] if r["id"] in behavior}) for i in range(7)]
            reasons = {k: v for found in pool.map(_screen, jobs) for k, v in found.items()}
        files.append([{**r, "user": strip_openings(r["user"]), "clear": not reasons[r["id"]]} for r in rows])
        info.append({"prepared": len(rows), "clear": sum(t["clear"] for t in files[-1]),
                     "rejected_share": round(sum(map(bool, reasons.values())) / len(rows), 4),
                     "rejected_by": dict(Counter(x for r in reasons.values() for x in {_layer(y) for y in r}))})
    corpus = [{**r, "user": strip_openings(r["user"])} for r in read_jsonl(ROUND5)]
    near = near_duplicates([t for f in files for t in f if t["clear"]], corpus)
    counts = [count(x, y, near, s) for s in range(SEEDS) for x, y in (files, files[::-1])]
    seeds = [[statistics.mean(p) for p in zip(*counts[2 * s:2 * s + 2])] for s in range(SEEDS)]  # both directions averaged
    mean = [statistics.mean(c) for c in zip(*seeds)]
    ranked = sorted(seeds, key=lambda c: steady(c[2], c[3], FILES))
    cases = {"lowest": lambda f: steady(*ranked[0][2:], f), "middle": lambda f: steady(*mean[2:], f),
             "highest": lambda f: steady(*ranked[-1][2:], f), "slowing": lambda f: slowing(mean, f)}
    usable = {k: round(YIELD * f(FILES)) for k, f in cases.items()}
    report = {
        "files": info, "unique_alone": [round(statistics.mean(c[2] for c in counts[i::2]), 1) for i in (0, 1)],
        "unique_quarter_half_one_two": [round(x, 1) for x in mean],
        "growth_per_doubling": [round(math.log2(b / x), 3) for x, b in zip(mean, mean[1:])],
        "usable_in_50_files": usable, "without_close_variants": {k: round(v * (1 - VARIANTS)) for k, v in usable.items()},
        "files_needed": {k: files_needed(lambda n: YIELD * f(n), NEEDED) for k, f in cases.items()},
        "files_needed_without_close_variants": {k: files_needed(lambda n: YIELD * (1 - VARIANTS) * f(n), NEEDED) for k, f in cases.items()},
        "needed": NEEDED, "verdict": verdict(usable["lowest"], usable["slowing"])}
    write_private(a.out, json.dumps({**report, "counts": counts}, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
