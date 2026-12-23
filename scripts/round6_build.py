"""Round 6 build, first part: download source files in batches and keep the distinct tasks (configs/round6_build.json, steps 1 to 4).

    uv run --offline --no-sync python -m scripts.round6_build types --arrow PYTHON
    uv run --offline --no-sync python -m scripts.round6_build batch --arrow PYTHON [--batches N]
    uv run --offline --no-sync python -m scripts.round6_build lists
    uv run --offline --no-sync --with torch --with transformers python -m scripts.round6_build clean
    uv run --offline --no-sync python -m scripts.round6_build repair    # after labels/repair.jsonl is written

`PYTHON` is any Python with pyarrow. Batch 0 is the two files that were already here. The judged overlap check
(data_gen/round6_overlap.py) is used unchanged, with the word weights of file 40. A row that repeats a kept task, or that the
text layers reject, can never be kept, so the sandbox layer is not run on it. Every kept row has passed all three layers.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import random
import re
import shutil
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path

from data_gen import round6_overlap as ov
from data_gen.dedup import file_sha256
from data_gen.round6_source import ROUND5, Dropped, as_row, prepare, public_flags, read_jsonl, write_private
from data_gen.round6_supply import _hits, _prints, _screen, near_duplicates
from eval.benchmarks import extract_code
from eval.sandbox import CompilePool, cleanup_job, run_binary

REPO = Path(__file__).resolve().parents[1]
ROUND6 = REPO / "data/synth/round6"
OUT = ROUND6 / "build"
FIRST = {40: ROUND6 / "overlap_v2", 7: ROUND6 / "second_file"}  # downloaded and checked before the build
WEIGHTS_SHA256 = "280f09f7c9e1b8c15431e95361ba66e650f3ed66884e22cb25c63544c99acce2"
DATASET, REVISION = "nvidia/OpenCodeInstruct", "8f3ba5bafe4d6e8db46082cf7ae6741bc370604d"
HUB = "https://huggingface.co"
FILES, BATCH_FILES, TARGET, MIN_FREE_GB, SEED, WORKERS = 50, 5, 7900, 8, 42, 7
MIN_ROWS_FOR_RATE = 1000
REPAIR_SEED = 43  # the first 300-row check used SEED


# ---------------------------------------------------------------- comparing tasks

def _split(text: str) -> list[str]:
    out, depth, start = [], 0, 0
    for i, c in enumerate(text):
        depth += (c in "[(<") - (c in "])>")
        if c == "," and depth == 0:
            out.append(text[start:i])
            start = i + 1
    return [x for x in [*out, text[start:]] if x.strip()]


def argument_key(signature: str) -> tuple[str, ...]:
    """Argument types without order, optionals or the kind of number. Only rows with the same key are compared."""
    rest, depth = signature[signature.index("(") + 1:], 1
    for end, c in enumerate(rest):
        depth += (c == "(") - (c == ")")
        if depth == 0:
            break
    kinds = (p.split(":", 1)[1].split("=")[0].strip() for p in _split(rest[:end]))
    return tuple(sorted(re.sub(r"\b(?:Int|Double)\b", "Num", k).replace("?", "") for k in kinds))


def own_cases(tests: str) -> list[tuple[list, object]]:
    """A row's own Swift tests as (arguments, result). A check that cannot be read is left out."""
    out = []
    for line in tests.splitlines():
        m = (re.fullmatch(r"do \{ let want: .*? = (?P<want>.*); assert\((?P<call>.*) == want\) \}", line)
             or re.fullmatch(r"assert\(closeEnough\((?P<call>\w+\(.*\)), (?P<want>.*)\)\)", line))
        if m:
            try:
                out.append(ov.read_assertion(f"{m['call']} == {m['want']}"))
            except ValueError:
                pass
    return out


def twins(new: list[str], got: dict[str, set], done: set, readable: set) -> dict[str, set | None]:
    """{new row: rows that solve its tests and whose tests it solves}. None: the row could not be compared."""
    return {i: {j for j in got[i] if j != i and (i in got.get(j, ()) or j not in done)}
            if i in done and i in readable else None for i in new}


def same_behavior(new: list[dict], old: list[dict]) -> dict[str, set | None]:
    """Runs new answers on the tests of new and old rows, and old answers on the tests of new rows, in the sandbox."""
    cases = {r["id"]: own_cases(r["tests"]) for r in [*new, *old]}
    cases = {i: [(repr(a), repr(w)) for a, w in c] for i, c in cases.items() if len(c) >= 3}
    groups = defaultdict(lambda: ([], []))
    for side, rows in enumerate((new, old)):
        for r in rows:
            groups[argument_key(r["signature"])][side].append(r)
    jobs = []
    for fresh, known in groups.values():
        tests = lambda rows: {r["id"]: cases[r["id"]] for r in rows if r["id"] in cases}
        for rows, against in ((fresh, tests([*fresh, *known])), (known, tests(fresh))):
            if against:
                jobs += [(rows[i:i + ov.BATCH], against) for i in range(0, len(rows), ov.BATCH)]
    got, done = {r["id"]: set() for r in new}, set()
    with CompilePool(workers=1) as pool:
        built = pool.compile(ov.SHIM)
        if not built.ok:
            raise RuntimeError(f"sandbox shim: {built.stderr[:500]}")

        def one(args) -> list[dict]:
            rows, against = args
            job = pool.new_job("")
            try:
                shutil.copy2(built.job_dir / "a.out", job / "a.out")
                shutil.copyfile(ov.HARNESS, job / "harness.py")
                payload = {"cases": against, "rows": [{"id": r["id"], "name": r["name"], "code": ov._code(r)} for r in rows]}
                (job / "job.json").write_text(json.dumps(payload), encoding="utf-8")
                for f in ("harness.py", "job.json"):
                    (job / f).chmod(0o644)
                ran = run_binary(job, image=pool.image, run_timeout_s=ov.BATCH_TIMEOUT_S,
                                 max_output_bytes=8 * 2**20, max_capture_bytes=8 * 2**20)
                return [json.loads(x) for x in ran.stdout.splitlines() if x.startswith("{") and x.endswith("}")]
            finally:
                cleanup_job(job)

        try:
            with concurrent.futures.ThreadPoolExecutor(WORKERS) as ex:
                for part in ex.map(one, sorted(jobs, key=lambda j: -len(j[0]) * len(j[1]))):
                    for r in part:
                        got.setdefault(r["id"], set()).update(r["match"])
                        if r["status"] == "done":
                            done.add(r["id"])
        finally:
            cleanup_job(built.job_dir)
    return twins([r["id"] for r in new], got, done, set(cases))


def pick(order: list[str], near: dict[str, set[str]], same, old: set[str]) -> list[str]:
    """Rows to keep, in order: no near duplicate and no row with the same behavior as an earlier kept one. A row that was only
    blocked by a row that is then dropped gets its turn. `same(new, kept)` returns what twins() returns."""
    kept, left = [], list(order)
    while left:
        trial, seen = [], set()
        for i in left:
            if not near[i] & seen:
                trial.append(i)
                seen.add(i)
        found, have = same(trial, list(kept)), {*kept, *old}
        for i in trial:
            if found.get(i) is not None and not found[i] & have:
                kept.append(i)
                have.add(i)
        left = [i for i in left if i not in seen and not near[i] & have]
    return kept


# ---------------------------------------------------------------- batches

def main_type(blocks: list[list]) -> str:
    total = Counter()
    for kind, _, n in blocks:
        total[kind] += n
    return total.most_common(1)[0][0]


def rates(reports: list[dict]) -> dict[str, float]:
    """New distinct tasks per source row, from the last batch with enough rows of the type."""
    out = {}
    for r in reports:
        for kind, n in r["source_rows"].items():
            if n >= MIN_ROWS_FOR_RATE:
                out[kind] = r["new_distinct"].get(kind, 0) / n
    return out


def next_batch(types: dict[int, list], done: set[int], rate: dict[str, float]) -> list[int]:
    """Two files of the best type and one of each other type. Places that are left go round again from the next best type."""
    left = defaultdict(list)
    for f in random.Random(SEED).sample(sorted(types), len(types)):
        if f not in done:
            left[main_type(types[f])].append(f)
    best = sorted(left, key=lambda k: (-rate.get(k, 0), k))
    wanted = best[:1] + best + best[1:] + best * BATCH_FILES
    out = []
    for k in wanted:
        if left[k] and len(out) < BATCH_FILES:
            out.append(left[k].pop(0))
    return out


def stop_reason(distinct: int, files_left: int, free_gb: float) -> str | None:
    if distinct >= TARGET:
        return "target"
    if not files_left:
        return "all files used"
    return "disk" if free_gb < MIN_FREE_GB else None


# ---------------------------------------------------------------- files

def file_name(n: int) -> str:
    return f"data/train-{n:05d}-of-{FILES:05d}.parquet"


def file_url(n: int) -> str:
    return f"{HUB}/datasets/{DATASET}/resolve/{REVISION}/{file_name(n)}"


def curl(url: str, *options: str) -> bytes:
    return subprocess.run(["curl", "-fsSL", "--retry", "3", "--connect-timeout", "10", "--max-time", "600", *options, url],
                          capture_output=True, check=True).stdout


def fetch(url: str, out: Path, expected: dict) -> None:
    """Downloads to a temporary name. The final name exists only for a file with the expected size and hash."""
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_suffix(".part")
    curl(url, "-o", str(part))
    if part.stat().st_size != expected["size"] or file_sha256(part) != expected["sha256"]:
        raise ValueError(f"{url}: size or hash does not match")
    part.rename(out)


def _prepare(lines: list[str]) -> list:
    out = []
    for line in lines:
        try:
            out.append(prepare(json.loads(line)))
        except Dropped as e:
            out.append(e.reason)
    return out


def prepare_file(parquet: Path, arrow: str, out: Path) -> None:
    """Same rows as `python -m data_gen.round6_source` before its screens, without writing the score-1 rows to disk."""
    if (out / "prepared.jsonl").exists():
        return
    run = subprocess.Popen([arrow, "-I", "-B", str(REPO / "data_gen/round6_parquet.py"), "rows", str(parquet)],
                           stdout=subprocess.PIPE, text=True, encoding="utf-8")
    lines = [x.rstrip("\n") for x in run.stdout]
    if run.wait():
        raise RuntimeError(f"{parquet.name}: could not be read")
    with concurrent.futures.ProcessPoolExecutor(WORKERS) as pool:
        got = [x for part in pool.map(_prepare, [lines[i:i + 1000] for i in range(0, len(lines), 1000)]) for x in part]
    rows = [{**r, "position": i} for i, r in enumerate(got) if isinstance(r, dict)]
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    write_private(out / "manifest.json", json.dumps({
        "source_rows_with_score_1": len(lines), "dropped": dict(Counter(r for r in got if isinstance(r, str)).most_common()),
        "prepared": len(rows), "prepared_sha256": hashlib.sha256(text.encode()).hexdigest()}, indent=1) + "\n")
    write_private(out / "prepared.jsonl", text)


# ---------------------------------------------------------------- one batch

def hide(r: dict) -> dict:
    return {**r, "user": ov.strip_openings(r["user"])}


def _text_layers(args) -> dict[str, str]:
    rows, weights = args
    wording, exact = ov.Wording(weights, ov.public_descriptions()), ov.exact_flags(rows)
    out = {}
    for r in rows:
        if r["id"] in exact:
            out[r["id"]] = f"exact:{exact[r['id']]}"
        else:
            near = wording.scores(r["user"])
            best = max(near, key=near.get)
            if near[best] >= ov.LINE:
                out[r["id"]] = f"wording:{best}"
    return out


def process(rows: list[dict], old: list[dict], weights: list[dict], known: dict[str, dict]) -> tuple[list[dict], dict, dict, dict]:
    """(new distinct clear rows, {row: why it was dropped}, sandbox results, seconds per step). `old` rows are already kept."""
    why, clock, t = {}, {}, time.monotonic()

    def lap(name):
        nonlocal t
        clock[name], t = round(time.monotonic() - t), time.monotonic()

    parts = lambda xs: [p for i in range(WORKERS) if (p := xs[i::WORKERS])]
    corpus = [hide(r) for r in read_jsonl(ROUND5)] + [as_row(hide(r)) for r in old]
    with concurrent.futures.ProcessPoolExecutor(WORKERS) as pool:
        prints = [x for p in pool.map(_prints, parts(corpus)) for x in p]
        pieces = parts(rows)
        fresh = list(pool.map(_prints, [[as_row(hide(r)) for r in p] for p in pieces]))
        for p, hits in zip(pieces, pool.map(_hits, [(prints, f) for f in fresh])):
            why.update({p[i]["id"]: "repeats_text" for i, _ in hits})
        lap("text_repeats")
        left = [r for r in rows if r["id"] not in why]
        for found in pool.map(_text_layers, [(p, weights) for p in parts(left)]):
            why.update(found)
        left = [r for r in left if r["id"] not in why]
    lap("text_layers")
    behavior = {r["id"]: known[r["id"]] for r in left if r["id"] in known}
    behavior.update(ov.run_behavior([r for r in left if r["id"] not in behavior], ov.benchmark_cases(), workers=WORKERS))
    lap("sandbox")
    with concurrent.futures.ProcessPoolExecutor(WORKERS) as pool:
        jobs = [(p, weights, {r["id"]: behavior[r["id"]] for r in p if r["id"] in behavior}) for p in parts(left)]
        for found in pool.map(_screen, jobs):
            why.update({i: reasons[0] for i, reasons in found.items() if reasons})
    left = [r for r in left if r["id"] not in why]
    near, byid = near_duplicates([hide(r) for r in left], []), {r["id"]: r for r in left}
    lap("near_duplicates")
    kept = pick([r["id"] for r in left], near,
                lambda new, now: same_behavior([byid[i] for i in new], [*old, *(byid[i] for i in now)]), {r["id"] for r in old})
    have = set(kept)
    why.update({i: "repeats_a_kept_row" for i in byid if i not in have})
    lap("same_behavior")
    return [byid[i] for i in kept], why, behavior, clock


def kind(r: dict) -> str:
    return f"{r['domain']}/{r['generation_algorithm']}"


def batch_dirs() -> list[Path]:
    return sorted(d for d in (OUT / "batches").glob("*") if (d / "report.json").exists())


def run_batch(number: int, files: list[int], old: list[dict], types: dict[int, list], arrow: str) -> dict:
    expected, rows, known, seconds = json.loads((OUT / "expected.json").read_text()), [], {}, {}
    for f in files:
        folder, t = FIRST.get(f, OUT / "files" / f"{f:05d}"), time.monotonic()
        if f not in FIRST:
            parquet = OUT / "parquet" / Path(file_name(f)).name
            if not parquet.exists():
                fetch(file_url(f), parquet, expected[str(f)])
            prepare_file(parquet, arrow, folder)
        else:
            known.update({b["id"]: b for b in read_jsonl(folder / "behavior.jsonl")})
        rows += [{**r, "file": f} for r in read_jsonl(folder / "prepared.jsonl")]
        seconds[f"file_{f}"] = round(time.monotonic() - t)
    weights = read_jsonl(FIRST[40] / "prepared.jsonl")
    if ov.Wording(weights, ov.public_descriptions()).sha256() != WEIGHTS_SHA256:
        raise ValueError("the word weights are not the judged ones")
    random.Random(SEED + number).shuffle(rows)
    seen = {r["id"] for r in old}
    if len({r["id"] for r in rows} | seen) != len(rows) + len(seen):
        raise ValueError("a source row appears twice")
    new, why, behavior, clock = process(rows, old, weights, known)
    source = Counter()
    for f in files:
        for name, _, n in types[f]:
            source[name] += n
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in new)
    report = {"batch": number, "files": files, "source_rows": dict(source), "prepared": len(rows),
              "dropped": dict(Counter(w.split(":")[0] for w in why.values()).most_common()),
              "new_distinct": dict(Counter(map(kind, new))), "new": len(new), "distinct_so_far": len(old) + len(new),
              "seconds": {**seconds, **clock}, "kept_sha256": hashlib.sha256(text.encode()).hexdigest()}
    out = OUT / "batches" / f"{number:02d}"
    write_private(out / "kept.jsonl", text)
    write_private(out / "behavior.jsonl", "".join(json.dumps(b) + "\n" for b in behavior.values()))
    write_private(out / "dropped.json", json.dumps(why) + "\n")
    write_private(out / "report.json", json.dumps(report, indent=1) + "\n")
    return report


def read_types(arrow: str) -> None:
    """Expected sizes and hashes from the hub, then the blocks of every file."""
    listed = {x["path"]: x for x in json.loads(curl(f"{HUB}/api/datasets/{DATASET}/tree/{REVISION}/data"))}
    expected = {f: {"size": listed[file_name(f)]["size"], "sha256": listed[file_name(f)]["lfs"]["oid"]} for f in range(FILES)}
    urls = {file_url(f): f for f in range(FILES)}
    call = lambda us: subprocess.run([arrow, "-I", "-B", str(REPO / "data_gen/round6_parquet.py"), "types", *us],
                                     capture_output=True, text=True, check=True).stdout
    with concurrent.futures.ThreadPoolExecutor(5) as ex:
        got = [json.loads(x) for part in ex.map(call, [[f"{expected[f]['size']}:{u}" for u, f in urls.items()][i::5] for i in range(5)]) for x in part.splitlines()]
    types = {urls[g["url"]]: g["blocks"] for g in got}
    write_private(OUT / "expected.json", json.dumps(expected, indent=1) + "\n")
    write_private(OUT / "types.json", json.dumps({f: types[f] for f in range(FILES)}, indent=None) + "\n")
    print(json.dumps({"files": len(types), "bytes_read": sum(g["bytes_read"] for g in got),
                      "download_gb": round(sum(e["size"] for f, e in expected.items() if f not in FIRST) / 1e9, 2)}))


# ---------------------------------------------------------------- step 4: lists to read, and what the labels remove

def dropped_matches(ran: dict, scores: dict[str, float], easy: set[str]) -> list[str]:
    """Benchmark tasks that the row's answer solves in full, but that the judged check let through for little shared wording."""
    return [t for t in ran["match"] if t in easy and scores[t] < ov.FLOOR]


def _name_words(name: str) -> set[str]:
    name = re.sub(r"^(?:HumanEval|mbpp)_\d+_|^swifteval_\d+$", "", name)
    return {re.sub(r"s$", "", w.lower()) for w in re.findall(r"[A-Z]?[a-z]+|[A-Z]+|\d+", name)}


def name_likeness(task: str, name: str) -> float:
    a, b = _name_words(task), _name_words(name)
    return len(a & b) / len(a | b) if a and b else 0


def nearest(scores: dict[str, dict[str, float]], names: dict[str, str], n: int) -> dict[str, list[str]]:
    """{benchmark task: the n rows closest to it by wording plus half the likeness of the function names}"""
    tasks = sorted({t for s in scores.values() for t in s})
    return {t: sorted(scores, key=lambda i: (-scores[i].get(t, 0) - name_likeness(t, names[i]) / 2, i))[:n] for t in tasks}


def to_remove(labels: list[dict], order: list[str], keep_one: bool = True) -> dict[str, str]:
    """Every row that is a benchmark task, and every variant after the first one (in `order`) of the same benchmark task.
    Without `keep_one` no variant stays."""
    tasks, place = defaultdict(lambda: defaultdict(set)), {i: n for n, i in enumerate(order)}
    for x in labels:
        if x["label"] not in ("same", "variant", "different") or x["id"] not in place:
            raise ValueError(f"unknown label or row: {x}")
        tasks[x["label"]][x["id"]].add(x["benchmark"])
    out, used = {i: "same" for i in tasks["same"]}, set()
    for i in sorted(set(tasks["variant"]) - set(out), key=place.get):
        if not keep_one or tasks["variant"][i] & used:
            out[i] = "variant"
        else:
            used |= tasks["variant"][i]
    return out


def leave_out(rows: list[dict], reasons: list[tuple[str, object]]) -> tuple[list[dict], dict[str, int]]:
    """(rows that no reason names, how many rows left for each reason). A row counts for the first reason that names it."""
    why = {r["id"]: next((name for name, ids in reasons if r["id"] in ids), None) for r in rows}
    return [r for r in rows if not why[r["id"]]], dict(Counter(w for w in why.values() if w))


def reading_sample(rows: list[dict], n: int, each: int, seed: int) -> list[str]:
    """`n` random row ids with at least `each` of every type, or all of a smaller type."""
    byid = {r["id"]: r for r in rows}
    order = random.Random(seed).sample(sorted(byid), len(byid))
    first, types = [], Counter()
    for i in order:
        types[kind(byid[i])] += 1
        if types[kind(byid[i])] <= each:
            first.append(i)
    taken = set(first)
    return (first + [i for i in order if i not in taken])[:n]


def _private(rows: list[dict]) -> set[str]:
    from data_gen.round5_dataset import R4
    from scripts.round6_pilot import private_ids
    return private_ids(rows, read_jsonl(R4 / "sft_val.jsonl"))


def clean() -> dict:
    """Takes out the rows that were labelled while reading (no variant stays) and the private-test matches, then draws the
    300 rows to read. Round 5 rows: old public check, labels, and the two text layers of the judged check with the answer."""
    parts = lambda xs: [p for i in range(WORKERS) if (p := xs[i::WORKERS])]
    kept, weights = [r for d in batch_dirs() for r in read_jsonl(d / "kept.jsonl")], read_jsonl(FIRST[40] / "prepared.jsonl")
    old = [{**r, "tests": r.get("tests") or "", "signature": "", "name": "", "answer": extract_code(r["assistant"])}
           for r in read_jsonl(ROUND5)]
    labels = {n: to_remove(read_jsonl(OUT / f"labels/{n}.jsonl"), [r["id"] for r in rows], keep_one=False)
              for n, rows in (("new", kept), ("round5", old))}
    new, why = leave_out(kept, [("label", labels["new"])])
    with concurrent.futures.ProcessPoolExecutor(WORKERS) as pool:
        text = pool.map(_text_layers, [(p, weights) for p in parts(old)])
        private = set().union(*pool.map(_private, parts([as_row(r) for r in new])))
        old_private = _private(read_jsonl(ROUND5))
        text = {i: w for found in text for i, w in found.items()}
    new, more = leave_out(new, [("private_test", private)])
    left, old_why = leave_out(old, [("old_public_check", public_flags(old)), ("label", labels["round5"]),
                                    ("text_layers", text), ("private_test", old_private)])
    write_private(OUT / "clean/new.jsonl", body := "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in new))
    stay = {r["id"] for r in left}
    write_private(OUT / "clean/round5.jsonl", old_body := "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in read_jsonl(ROUND5) if r["id"] in stay))
    sample = reading_sample(new, 300, 50, SEED)
    write_private(OUT / "clean/sample.json", json.dumps(sample) + "\n")
    report = {"new": {"before": len(kept), "left_out": {**why, **more}, "labels": dict(Counter(labels["new"].values())), "after": len(new),
                      "by_type": dict(Counter(map(kind, new))), "sha256": hashlib.sha256(body.encode()).hexdigest()},
              "round5": {"before": len(old), "left_out": old_why, "after": len(left), "with_context": sum(bool(r["context"]) for r in left),
                         "sha256": hashlib.sha256(old_body.encode()).hexdigest()},
              "sample_by_type": dict(Counter(kind(r) for r in new if r["id"] in set(sample)))}
    write_private(OUT / "clean/report.json", json.dumps(report, indent=1) + "\n")
    return report


def repair_rows(rows: list[dict], labels: list[dict], read: set[str], n: int, each: int, seed: int) -> tuple[list[dict], dict[str, int], list[str]]:
    """(rows without a same-task or variant label, how many left for each label, ids to read). No row in `read` is drawn again."""
    gone = to_remove(labels, [r["id"] for r in rows], keep_one=False)
    left, _ = leave_out(rows, [("label", gone)])
    return left, dict(Counter(gone.values())), reading_sample([r for r in left if r["id"] not in read], n, each, seed)


def repair() -> dict:
    """Second cleaning, after every remaining row was read: takes the labelled rows out of clean/new.jsonl, writes the rest to
    clean2/ and draws 300 rows that the first 300-row check did not contain."""
    rows, read = read_jsonl(OUT / "clean/new.jsonl"), set(json.loads((OUT / "clean/sample.json").read_text()))
    labels = [x for n in ("sample", "repair") for x in read_jsonl(OUT / f"labels/{n}.jsonl")]
    left, count, sample = repair_rows(rows, labels, read, 300, 50, REPAIR_SEED)
    write_private(OUT / "clean2/new.jsonl", body := "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in left))
    write_private(OUT / "clean2/sample.json", json.dumps(sample) + "\n")
    report = {"before": len(rows), "left_out": count, "after": len(left), "by_type": dict(Counter(map(kind, left))),
              "sha256": hashlib.sha256(body.encode()).hexdigest(), "seed": REPAIR_SEED,
              "sample_by_type": dict(Counter(kind(r) for r in left if r["id"] in set(sample)))}
    write_private(OUT / "clean2/report.json", json.dumps(report, indent=1) + "\n")
    return report


def _scores(args) -> dict[str, dict[str, float]]:
    rows, weights = args
    wording = ov.Wording(weights, ov.public_descriptions())
    return {r["id"]: wording.scores(r["user"]) for r in rows}


def all_scores(rows: list[dict], weights: list[dict]) -> dict[str, dict[str, float]]:
    with concurrent.futures.ProcessPoolExecutor(WORKERS) as pool:
        return {k: v for part in pool.map(_scores, [(rows[i::WORKERS], weights) for i in range(WORKERS)]) for k, v in part.items()}


def reading_lists() -> dict:
    """Writes flagged.jsonl (full match dropped by the judged check, and either behaves like a confirmed row of that benchmark
    task or the task has no confirmed row) and nearest.json (five closest rows per benchmark task)."""
    kept = [r for d in batch_dirs() for r in read_jsonl(d / "kept.jsonl")]
    weights, easy = read_jsonl(FIRST[40] / "prepared.jsonl"), ov.easy_tasks(ov.benchmark_cases())
    ran = {b["id"]: b for d in [*FIRST.values(), *batch_dirs()] for b in read_jsonl(d / "behavior.jsonl")}
    scores = all_scores(kept, weights)
    dropped = {r["id"]: d for r in kept if (d := dropped_matches(ran[r["id"]], scores[r["id"]], easy))}
    need, have = {t for d in dropped.values() for t in d}, {r["id"] for r in kept}
    folders = [*FIRST.values(), *sorted((OUT / "files").glob("*"))]
    pool = {r["id"]: r for f in folders for r in read_jsonl(f / "prepared.jsonl")
            if r["id"] in ran and r["id"] not in have and need & set(ran[r["id"]]["match"])}
    pool_scores, confirmed = all_scores(list(pool.values()), weights), {}
    for t in need:
        close = [i for i in pool if t in ran[i]["match"] and pool_scores[i][t] >= ov.FLOOR]
        confirmed[t] = sorted(close, key=lambda i: (-pool_scores[i][t], i))[:3]
    use = sorted({i for v in confirmed.values() for i in v})
    found = same_behavior([r for r in kept if r["id"] in dropped], [pool[i] for i in use])
    out = []
    for r in kept:
        d = dropped.get(r["id"], [])
        like = [t for t in d if found.get(r["id"]) is None or found[r["id"]] & set(confirmed[t])]
        alone = [t for t in d if not confirmed[t]]
        if like or alone:
            out.append({"id": r["id"], "like_a_confirmed_row_of": like, "no_confirmed_row_for": alone})
    write_private(OUT / "lists/flagged.jsonl", "".join(json.dumps(x) + "\n" for x in out))
    write_private(OUT / "lists/nearest.json", json.dumps(nearest(scores, {r["id"]: r["name"] for r in kept}, 5)) + "\n")
    return {"kept": len(kept), "dropped_matches": len(dropped), "flagged": len(out),
            "behaves_like_a_confirmed_row": sum(bool(x["like_a_confirmed_row_of"]) for x in out)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["types", "batch", "lists", "clean", "repair"])
    ap.add_argument("--arrow", help="a Python that has pyarrow, for types and batch")
    ap.add_argument("--batches", type=int, default=1)
    a = ap.parse_args()
    if a.step == "types":
        return read_types(a.arrow)
    if a.step == "lists":
        return print(json.dumps(reading_lists()))
    if a.step == "clean":
        return print(json.dumps(clean()))
    if a.step == "repair":
        return print(json.dumps(repair()))
    types = {int(k): v for k, v in json.loads((OUT / "types.json").read_text()).items()}
    for _ in range(a.batches):
        reports = [json.loads((d / "report.json").read_text()) for d in batch_dirs()]
        old, done = [r for d in batch_dirs() for r in read_jsonl(d / "kept.jsonl")], {f for r in reports for f in r["files"]}
        free = shutil.disk_usage(REPO).free / 1e9
        if stop := stop_reason(len(old), len(types) - len(done), free):
            print(json.dumps({"stop": stop, "distinct": len(old), "free_gb": round(free, 1)}), flush=True)
            return
        files = next_batch(types, done, rates(reports)) if reports else list(FIRST)
        print(json.dumps(run_batch(len(reports), files, old, types, a.arrow)), flush=True)


if __name__ == "__main__":
    main()
