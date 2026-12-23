"""Runs inside the no-network sandbox: does a dataset answer solve a public benchmark task?

Standard library only. Reads /work/job.json {"cases": {task: [[args, expected], ...]}, "rows": [{"id", "name", "code"}]} and
prints one JSON line per row: {"id", "status", "match", "unresolved", "loose_match", "loose_unresolved"}. "loose" means that an
argument had to be dropped, packed or unpacked. Each answer runs in a child process. Anything that could not be judged is
reported as unresolved or by its status, never as clean.
"""

from __future__ import annotations

import collections.abc
import copy
import inspect
import itertools
import json
import math
import numbers
import os
import resource
import select
import signal
import sys
import time

CALL_S = 0.25        # one call
TASK_S = 1.0         # one benchmark task, all argument forms
SILENT_S = 3.0       # no news from the child: a loop that no signal can stop
ROW_S = 20.0         # one answer against every task
MEMORY = 400 * 2**20
KINDS = ("match", "unresolved", "loose_match", "loose_unresolved", "wrong")


def _nothing(x) -> bool:
    return x is None or (isinstance(x, collections.abc.Sized) and len(x) == 0) or (type(x) is int and x == -1)


def _items(x) -> list:
    return list(x.items()) if isinstance(x, dict) else list(itertools.islice(iter(x), 100_000))


def _same_bag(got: list, want: list) -> bool:
    rest = list(want)
    for g in got:
        for i, w in enumerate(rest):
            if same(g, w):
                del rest[i]
                break
        else:
            return False
    return not rest


def same(got, want) -> bool:
    """Equal up to letter case, list or tuple, rounding, set order, and the way 'nothing' is written."""
    if _nothing(got) or _nothing(want):
        return _nothing(got) and _nothing(want)
    if isinstance(got, numbers.Number) and isinstance(want, numbers.Number):
        if isinstance(got, int) and isinstance(want, int):
            return got == want
        if isinstance(got, complex) or isinstance(want, complex):
            return got == want
        g, w = float(got), float(want)
        return g == w or (math.isfinite(g) and math.isfinite(w) and abs(g - w) <= max(0.01 * abs(w), 0.0051))
    if isinstance(got, str) or isinstance(want, str):
        return isinstance(got, str) and isinstance(want, str) and got.strip().casefold() == want.strip().casefold()
    if not (isinstance(got, collections.abc.Iterable) and isinstance(want, collections.abc.Iterable)):
        return False
    a, b = _items(got), _items(want)
    if len(a) != len(b):
        return False
    unordered = isinstance(got, (set, frozenset)) or isinstance(want, (set, frozenset)) or (
        isinstance(got, dict) and isinstance(want, dict))
    return _same_bag(a, b) if unordered else all(map(same, a, b))


def argument_forms(least: int, most: int, all_args: list[list]) -> list:
    """Ways to hand a benchmark's arguments to a function that takes `least` to `most`, as (whole, form). Whole: every argument
    as it is, in any order. Not whole: extra ones dropped, all packed into one list, or one list unpacked."""
    m, forms = len(all_args[0]), []
    pick = itertools.permutations if m <= 5 else itertools.combinations
    for n in range(min(most, m), max(least, 1) - 1, -1):
        forms += [(n == m, lambda args, p=p: tuple(args[i] for i in p)) for p in pick(range(m), n)]
    if least <= 1 <= most and m >= 2:
        forms.append((False, lambda args: (list(args),)))
    if m == 1 and all(isinstance(a[0], (list, tuple)) for a in all_args):
        sizes = {len(a[0]) for a in all_args}
        if len(sizes) == 1 and 2 <= (n := sizes.pop()) and least <= n <= most:
            forms.append((False, lambda args: tuple(args[0])))
    return forms


class Late(BaseException):
    pass


late = False


def _alarm(*_):
    global late
    late = True
    raise Late


def call(fn, args, want) -> str:
    global late
    late = False
    args = copy.deepcopy(args)
    try:
        signal.setitimer(signal.ITIMER_REAL, CALL_S)
        ok = same(fn(*args), want)
        signal.setitimer(signal.ITIMER_REAL, 0)
        return "unresolved" if late else "right" if ok else "wrong"
    except (Late, MemoryError):
        return "unresolved"
    except BaseException:
        return "unresolved" if late else "wrong"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def judge(fn, forms: list, cases: list) -> str:
    """match: some form gets every case right. unresolved: some form was never seen to be wrong, but did not finish.
    A form that changes the arguments gives the loose_ kind, and a whole form always wins over it."""
    end, found = time.monotonic() + TASK_S, {"wrong"}
    for whole, form in forms:
        seen = set()
        for args, want in cases:
            seen.add("unresolved" if time.monotonic() > end else call(fn, form(args), want))
            if "wrong" in seen:
                break
        if "wrong" not in seen:
            found.add(("" if whole else "loose_") + ("match" if seen == {"right"} else "unresolved"))
    return next(k for k in KINDS if k in found)


def _load(row: dict):
    space = {"__name__": "answer"}
    exec(compile(row["code"], "answer", "exec"), space)
    fn = space[row["name"]]
    params = [p for p in inspect.signature(fn).parameters.values()
              if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    return fn, sum(p.default is p.empty for p in params), len(params)


def _child(row: dict, tasks: list, first: int, out: int) -> None:
    say = lambda *w: os.write(out, (" ".join(map(str, w)) + "\n").encode())
    null = os.open(os.devnull, os.O_RDWR)
    for fd in (0, 1, 2):
        os.dup2(null, fd)
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY, MEMORY))
    signal.signal(signal.SIGALRM, _alarm)
    try:
        signal.setitimer(signal.ITIMER_REAL, 2)
        fn, least, most = _load(row)
        signal.setitimer(signal.ITIMER_REAL, 0)
    except BaseException:
        signal.setitimer(signal.ITIMER_REAL, 0)
        say("not_loaded")
        os._exit(0)
    forms: dict = {}
    for i in range(first, len(tasks)):
        say("start", i)
        cases = tasks[i][1]
        say(judge(fn, argument_forms(least, most, [a for a, _ in cases]), cases), i)
    say("done")
    os._exit(0)


def run_row(row: dict, tasks: list) -> dict:
    result = {"id": row["id"], "status": "", **{k: [] for k in KINDS if k != "wrong"}}
    first, end = 0, time.monotonic() + ROW_S
    while not result["status"]:
        r, w = os.pipe()
        pid = os.fork()
        if pid == 0:
            os.close(r)
            try:
                _child(row, tasks, first, w)
            finally:
                os._exit(1)
        os.close(w)
        text, at = b"", None
        while True:
            wait = min(SILENT_S, end - time.monotonic())
            if wait <= 0 or not select.select([r], [], [], wait)[0]:
                break
            chunk = os.read(r, 65536)
            if not chunk:
                break
            *lines, text = (text + chunk).split(b"\n")
            for line in lines:
                word, _, n = line.decode().partition(" ")
                if word in ("not_loaded", "done"):
                    result["status"] = word
                elif word == "start":
                    at = int(n)
                else:
                    at = None
                    first = int(n) + 1
                    if word != "wrong":
                        result[word].append(tasks[int(n)][0])
        os.kill(pid, signal.SIGKILL)
        os.waitpid(pid, 0)
        os.close(r)
        if not result["status"]:
            if time.monotonic() > end:
                result["status"] = "out_of_time"
            elif at is None:
                result["status"] = "stopped"
            else:  # the child died or hung on this task
                result["unresolved"].append(tasks[at][0])
                first = at + 1
    return result


def main() -> None:
    job = json.load(open("/work/job.json"))
    tasks = [(t, [(eval(a), eval(w)) for a, w in cases]) for t, cases in job["cases"].items()]  # our own literals
    for row in job["rows"]:
        print(json.dumps(run_row(row, tasks)), flush=True)
    print("END", flush=True)


if __name__ == "__main__":
    main()
