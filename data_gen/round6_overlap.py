"""Public-benchmark overlap check for Round 6 source rows (plan and pass marks: configs/round6_overlap_v2.json).

Three layers. A row is rejected if any of them rejects it:
1. exact: the Round 4 and 5 tests for copied text, function names and whole descriptions. Their word-overlap tests, shared test
   values and detector v2 are off for this source: on 300 hand-labelled rows they rejected over a third of the unrelated tasks
   and caught one benchmark task that the behavior layer had not.
2. behavior: the row's own verified Python answer solves a HumanEval or MBPP task (runs in the no-network sandbox)
3. wording: rare words shared with a HumanEval, MBPP or SwiftEval description
The closed Rounds 4 and 5 keep their own checks. Nothing here changes data_gen/dedup.py or detector v2.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import random
import re
import shutil
import statistics
from collections import Counter
from pathlib import Path

from data_gen.dedup import MBPP_SWIFT_PATH, HeldOutDedup, canonicalize_identifier
from data_gen.round6_behavior import same
from data_gen.round6_source import ROUND5, as_row, detector_flags, public_flags, read_jsonl, unique_rows, write_private
from eval.benchmarks import ANY_FENCE_RE, load_humaneval_swift, load_mbpp_swift, load_swifteval
from eval.sandbox import CompilePool, cleanup_job, run_binary

HARNESS = Path(__file__).with_name("round6_behavior.py")
FLOOR, LINE = 0.10, 0.55  # chosen on the tuning labels by the rule in the plan, then frozen
BATCH = 64
BATCH_TIMEOUT_S = 900

# ---------------------------------------------------------------- public tests as plain values

_TOKEN = re.compile(r'\s*(?:(?P<num>-?\d[\d_]*(?:\.\d+)?(?:[eE][+-]?\d+)?)|(?P<str>"(?:\\.|[^"\\])*")'
                    r'|(?P<as>as (?=[\[(A-Z]))|(?P<word>\.?[A-Za-z_]\w*)|(?P<op>==|[\[\](),:]))')
_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "0": "\0", '"': '"', "'": "'", "\\": "\\"}


def _string(token: str) -> str:
    def one(m):
        if m[1].startswith("u{"):
            return chr(int(m[1][2:-1], 16))
        return _ESCAPES[m[1]]
    try:
        return re.sub(r"\\(u\{[0-9A-Fa-f]+\}|.)", one, token[1:-1], flags=re.S)
    except KeyError as e:
        raise ValueError(f"escape {e}") from None


class _Reader:
    """The literal subset of Swift that the MultiPL-E tests use."""

    def __init__(self, text: str):
        self.text, self.at = text, 0

    def peek(self):
        m = _TOKEN.match(self.text, self.at)
        if not m:
            if self.text[self.at:].strip():
                raise ValueError(f"cannot read {self.text[self.at:][:40]!r}")
            return None, "", len(self.text)
        return m.lastgroup, m[m.lastgroup], m.end()

    def take(self, want: str | None = None) -> str:
        kind, value, end = self.peek()
        if kind is None or (want is not None and value != want):
            raise ValueError(f"expected {want!r} at {self.text[self.at:][:40]!r}")
        self.at = end
        return value

    def group(self, close: str) -> list:
        """Items up to `close`, each (key or None, value). Argument labels are dropped."""
        out = []
        while self.peek()[1] != close:
            if self.peek()[1] == ":":  # [:]
                self.take()
                continue
            key, item = None, self.value(label=True)
            if self.peek()[1] == ":":
                self.take()
                key, item = item, self.value()
            out.append((key, item))
            if self.peek()[1] == ",":
                self.take()
        self.take(close)
        return out

    def skip_type(self) -> None:
        depth, i = 0, self.at
        while i < len(self.text):
            c = self.text[i]
            if c in "[(<":
                depth += 1
            elif c in "])>" and depth:
                depth -= 1
            elif depth == 0 and (c in "]),:" or self.text.startswith(" ==", i)):
                break
            i += 1
        self.at = i

    def value(self, label: bool = False):
        kind, token, _ = self.peek()
        if kind == "num":
            self.take()
            out = float(token) if re.search(r"[.eE]", token) else int(token)
        elif kind == "str":
            out = _string(self.take())
        elif token == "[":
            self.take()
            empty_dict = self.peek()[1] == ":"
            items = self.group("]")
            out = dict(items) if empty_dict or any(k is not None for k, _ in items) else [v for _, v in items]
        elif token == "(":
            self.take()
            items = [v for _, v in self.group(")")]
            out = items[0] if len(items) == 1 else tuple(items)
        elif kind == "word":
            self.take()
            if token in ("true", "false", "nil"):
                out = {"true": True, "false": False, "nil": None}[token]
            elif token.startswith(".") and self.peek()[1] == "(":  # .success(x), .intValue(x)
                self.take()
                ((_, out),) = self.group(")")
            elif label and self.peek()[1] == ":":
                return token
            else:
                raise ValueError(f"unknown word {token!r}")
        else:
            raise ValueError(f"cannot read {self.text[self.at:][:40]!r}")
        while self.peek()[0] == "as":
            self.take()
            self.skip_type()
        return out


def read_assertion(text: str) -> tuple[list, object]:
    """`f(a: 1, b: [2]) == 3` as ([1, [2]], 3)."""
    r = _Reader(text)
    r.take()
    r.take("(")
    args = [v for _, v in r.group(")")]
    r.take("==")
    want = r.value()
    if r.peek()[0] is not None:
        raise ValueError(f"left over: {text[r.at:][:40]!r}")
    return args, want


def _public() -> dict[str, dict]:
    return {**load_humaneval_swift(), **load_mbpp_swift()}


def benchmark_cases() -> dict[str, list[tuple[list, object]]]:
    return {t: [read_assertion(a) for a in re.findall(r"(?m)^assert\((.*)\)\s*$", p["tests"])] for t, p in _public().items()}


def _trivial_answers(args: list):
    """What a function that does almost nothing would return: an argument, its size, an end, an extreme, one more or less."""
    yield from args
    for a in [*args, args]:
        if isinstance(a, (int, float)) and not isinstance(a, bool):
            yield from (a - 1, a + 1)
        elif isinstance(a, (list, tuple, str)):
            yield from (len(a), len({repr(x) for x in a}), list(a), "".join(map(str, a)))
            yield from (a[0], a[-1]) if a else (None, None)
            try:
                yield from (min(a), max(a))
            except (TypeError, ValueError):  # mixed types or empty
                yield from (None, None)


def easy_tasks(cases: dict) -> set[str]:
    """Tasks where a match says little: two or fewer distinct results, or a trivial answer gets every case right."""
    out = set()
    for task, rows in cases.items():
        distinct: list = []
        for _, want in rows:
            if not any(same(want, d) for d in distinct):
                distinct.append(want)
        guesses = [[same(g, want) for g in _trivial_answers(args)] for args, want in rows]
        if len(distinct) <= 2 or (len({len(g) for g in guesses}) == 1 and any(map(all, zip(*guesses)))):
            out.add(task)
    return out


# ---------------------------------------------------------------- layer 2: behavior

# The pinned image has no python3 command, but it ships the interpreter library that the Swift debugger uses.
SHIM = '''import Foundation
let lib = dlopen("libpython3.11.so.1.0", RTLD_NOW | RTLD_GLOBAL)!
typealias Main = @convention(c) (Int32, UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>) -> Int32
let main = unsafeBitCast(dlsym(lib, "Py_BytesMain")!, to: Main.self)
var argv: [UnsafeMutablePointer<CChar>?] = [strdup("python3"), strdup("-I"), strdup("/work/harness.py"), nil]
exit(argv.withUnsafeMutableBufferPointer { main(3, $0.baseAddress!) })
'''


def _code(row: dict) -> str:
    m = ANY_FENCE_RE.search(row["python"])
    return m.group(1) if m else row["python"]


def run_behavior(rows: list[dict], cases: dict, workers: int = 6) -> dict[str, dict]:
    """{row id: {"status", "match", "unresolved", "loose_match", "loose_unresolved"}}. A row that is missing from the result was not judged."""
    text = {t: [(repr(a), repr(w)) for a, w in c] for t, c in cases.items()}
    batches = [rows[i:i + BATCH] for i in range(0, len(rows), BATCH)]
    with CompilePool(workers=1) as pool:
        built = pool.compile(SHIM)
        if not built.ok:
            raise RuntimeError(f"sandbox shim: {built.stderr[:500]}")

        def one(batch: list[dict]) -> list[dict]:
            job = pool.new_job("")
            try:
                shutil.copy2(built.job_dir / "a.out", job / "a.out")
                shutil.copyfile(HARNESS, job / "harness.py")
                payload = {"cases": text, "rows": [{"id": r["id"], "name": r["name"], "code": _code(r)} for r in batch]}
                (job / "job.json").write_text(json.dumps(payload), encoding="utf-8")
                for f in ("harness.py", "job.json"):
                    (job / f).chmod(0o644)
                done = run_binary(job, image=pool.image, run_timeout_s=BATCH_TIMEOUT_S,
                                  max_output_bytes=8 * 2**20, max_capture_bytes=8 * 2**20)
                if "END" not in done.stdout.splitlines():
                    print(f"sandbox batch ended early: {done.status} {done.stderr[-300:]}")
                return [json.loads(x) for x in done.stdout.splitlines() if x.startswith("{") and x.endswith("}")]
            finally:
                cleanup_job(job)

        try:
            with concurrent.futures.ThreadPoolExecutor(workers) as ex:
                return {r["id"]: r for part in ex.map(one, batches) for r in part}
        finally:
            cleanup_job(built.job_dir)


def lookup_answers(cases: dict) -> list[dict]:
    """For pass mark b: an answer to each task that only knows the task's own tests, renamed, with arguments reversed."""
    out = []
    for task, rows in cases.items():
        names = [f"a{i}" for i in range(len(rows[0][0]))]
        out.append({"id": task, "name": "zq", "python":
                    f"T = {rows!r}\ndef zq({', '.join(reversed(names))}):\n    for args, want in T:\n"
                    f"        if repr(args) == repr([{', '.join(names)}]):\n            return want\n    raise KeyError\n"})
    return out


# ---------------------------------------------------------------- stock openings

_OPENINGS = (
    r"\byou (?:are|will be|have been) (?:given|provided with|provided|tasked with|tasked to|asked to)\b",
    r"\byour (?:task|goal|job|objective) is to\b",
    r"\b(?:write|writing|implement|implementing|create|creating|develop|developing|design|designing) "
    r"(?:a|an|the) (?:(?:swift|python|recursive|new|efficient|optimized) ){0,2}function\b",
    r"\b(?:the|your) (?:function|solution|implementation) (?:should|must)\b",
)
OPENINGS_RE = re.compile("|".join(_OPENINGS), re.I)
OPENINGS_SHA256 = "a32563c0174f929789c1114cb02e99734530cec54a18f341d8fe34cc0c83165f"


def pattern_sha256() -> str:
    return hashlib.sha256(OPENINGS_RE.pattern.encode()).hexdigest()


def strip_openings(text: str) -> str:
    return OPENINGS_RE.sub(" ", text)


# ---------------------------------------------------------------- layer 3: wording

_NOT_WORDING = re.compile(
    r"Return only the complete.*"                                        # the fixed closing instruction
    r"|Example: `[^\n]*"                                                 # examples carry data, not wording
    r"|^(?:/// ?)?>>>[^\n]*(?:\n(?!func )[^\n]*)?"
    r"|(?:\*\*Constraints:?\*\*|^/// ?Constraints:).*?(?=\n\n|\n///\s*\n|\n(?:/// ?)?>>>|\nfunc |\Z)",
    re.S | re.M)
_SAME_WORD = {"list": "array", "lists": "array", "arrays": "array", "none": "nil", "integers": "integer",
              "swiftthon": "", "swift": "", "coswift": "copy"}


def words(text: str) -> list[str]:
    text = strip_openings(_NOT_WORDING.sub(" ", text))
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text).replace("_", " ").lower()
    out = []
    for w in re.findall(r"[a-z]{2,}", text):
        w = _SAME_WORD.get(w, w)
        out.append(re.sub(r"(?:ations?|ings?|ed|es|s|ly)$", "", w) if len(w) > 4 else w)
    return [w for w in out if w]


def public_descriptions() -> dict[str, str]:
    out = {t: p["prompt"] for t, p in _public().items()}
    swifteval = load_swifteval()
    for p in swifteval.values() if isinstance(swifteval, dict) else swifteval:
        out[f"swifteval_{p['id']}"] = f"{p['query']}\n{p['entrypoint']}"
    return out


class Wording:
    """Cosine of rare-word weights. Popular tasks count once per function name, so they do not lower their own weight."""

    def __init__(self, rows: list[dict], descriptions: dict[str, str]):
        first = {}
        for r in rows:
            first.setdefault(canonicalize_identifier(r["name"]), r)
        texts = {t: words(d) for t, d in descriptions.items()}
        docs = [set(words(r["user"])) for r in first.values()] + [set(w) for w in texts.values()]
        self.total, self.seen = len(docs), Counter(w for d in docs for w in d)
        self.tasks = {t: self._vector(w) for t, w in texts.items()}

    def weight(self, word: str) -> float:
        return math.log((self.total + 1) / (self.seen[word] + 1))

    def _vector(self, ws: list[str]) -> dict[str, float]:
        v = {w: (1 + math.log(n)) * self.weight(w) for w, n in Counter(ws).items()}
        size = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {w: x / size for w, x in v.items()}

    def scores(self, text: str) -> dict[str, float]:
        v = self._vector(words(text))
        return {t: sum(x * v[w] for w, x in b.items() if w in v) for t, b in self.tasks.items()}

    def sha256(self) -> str:
        return hashlib.sha256(json.dumps([self.total, sorted(self.seen.items())]).encode()).hexdigest()


# ---------------------------------------------------------------- layer 1: exact, and the verdict

def exact_flags(tasks: list[dict]) -> dict[str, str]:
    """HeldOutDedup with every fuzzy test turned off."""
    off = 10 ** 9
    dedup, out = HeldOutDedup(mbpp_path=MBPP_SWIFT_PATH, max_ngram_overlap=off, max_combined_ngram_overlap=off,
                              max_jaccard=off, max_containment=off), {}
    dedup.held_out_values = []
    for r in (as_row(t, t.get("answer", "")) for t in tasks):
        hit, why = dedup.check(r["user"], r.get("assistant", ""), context="", tests=r["tests"])
        if hit:
            out[r["id"]] = why
    return out


def verdict(row_id: str, behavior: dict, *, exact: dict, scores: dict, easy: set, line: float, floor: float) -> list[str]:
    """Every reason to reject the row. Empty means clean. A row that was not judged is never clean."""
    out, near = [], scores[row_id]
    if row_id in exact:
        out.append(f"exact:{exact[row_id]}")
    ran = behavior.get(row_id)
    if ran is None or ran["status"] != "done":
        out.append(f"not_run:{ran['status'] if ran else 'missing'}")
    else:
        for kind, name in (("match", "behavior"), ("unresolved", "unresolved")):
            out += [f"{name}:{t}" for t in ran[kind] if t not in easy or near[t] >= floor]
            out += [f"{name}:{t}" for t in ran.get(f"loose_{kind}", ()) if near[t] >= floor]
    best = max(near, key=near.get)
    if near[best] >= line:
        out.append(f"wording:{best}")
    return out


# ---------------------------------------------------------------- command line

def screen(tasks: list[dict], everything: list[dict], behavior: dict) -> dict[str, list[str]]:
    """{row id: reasons to reject}. `everything` is the whole prepared file, which sets the word weights."""
    wording, easy, exact = Wording(everything, public_descriptions()), easy_tasks(benchmark_cases()), exact_flags(tasks)
    return {t["id"]: verdict(t["id"], behavior, exact=exact, scores={t["id"]: wording.scores(t["user"])}, easy=easy,
                             line=LINE, floor=FLOOR) for t in tasks}


def _layer(reason: str) -> str:
    return {"exact": "1_exact", "wording": "3_wording"}.get(reason.split(":")[0], "2_behavior")


def _table(labels: list[dict], rejected: dict[str, set]) -> dict:
    total = Counter(x["label"] for x in labels)
    return {name: {k: f"{sum(x['id'] in ids for x in labels if x['label'] == k)}/{total[k]}"
                   for k in ("same", "variant", "different")} for name, ids in rejected.items()}


def measure(rows: list[dict], labels: list[dict], behavior: dict) -> dict:
    byid = {r["id"]: r for r in rows}
    tasks = [byid[x["id"]] for x in labels]
    reasons = screen(tasks, rows, behavior)
    old_rows = [as_row(t) for t in tasks]
    before = set(public_flags(old_rows)) | detector_flags(old_rows)
    layers = {n: {i for i, r in reasons.items() if any(_layer(x) == n for x in r)} for n in ("1_exact", "2_behavior", "3_wording")}
    return {"table": _table(labels, {"check_used_in_the_pilot": before, "new_check": {i for i, r in reasons.items() if r}, **layers}),
            "missed_same": [x for x in labels if x["label"] == "same" and not reasons[x["id"]]],
            "rejected_different": {x["id"]: reasons[x["id"]] for x in labels if x["label"] == "different" and reasons[x["id"]]}}


def _growth(args) -> list[int]:
    tasks, corpus, seed, sizes = args
    order = random.Random(seed).sample(tasks, len(tasks))
    kept = {t["id"] for t in unique_rows([t for t in order if t["clear"]], corpus)[0]}
    return [sum(t["id"] in kept for t in order[:n]) for n in sizes]


def recount(rows: list[dict], reasons: dict[str, list[str]], orders: int = 20, files: int = 50) -> dict:
    """Unique clear rows at a quarter, half and all of the file over random orders, and the growth to `files` files."""
    hide = lambda r: {**r, "user": strip_openings(r["user"])}
    tasks = [{**hide(r), "clear": not reasons[r["id"]]} for r in rows]
    sizes = [len(rows) // 4, len(rows) // 2, len(rows)]
    corpus = [hide(r) for r in read_jsonl(ROUND5)]
    with concurrent.futures.ProcessPoolExecutor(7) as pool:
        counts = list(pool.map(_growth, [(tasks, corpus, s, sizes) for s in range(orders)]))
    exponents = sorted(math.log(c[2] / c[0]) / math.log(4) for c in counts)
    unique = statistics.mean(c[2] for c in counts)
    low, mid, high = exponents[0], statistics.median(exponents), exponents[-1]
    return {"prepared": len(rows), "clear": sum(t["clear"] for t in tasks),
            "unique_at_quarter_half_all": [round(statistics.mean(c[i] for c in counts), 1) for i in range(3)],
            "growth_exponent": {"low": round(low, 3), "middle": round(mid, 3), "high": round(high, 3)},
            f"unique_in_{files}_files": {k: round(unique * files ** e) for k, e in (("low", low), ("middle", mid), ("high", high))}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("step", choices=["behavior", "measure", "recount"])
    ap.add_argument("--rows", type=Path, required=True, help="prepared rows, with the source's Python answer in 'python'")
    ap.add_argument("--behavior", type=Path, help="output of the behavior step")
    ap.add_argument("--labels", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows = read_jsonl(a.rows)
    if a.step == "behavior":
        got = run_behavior(rows, benchmark_cases(), workers=7)
        write_private(a.out, "".join(json.dumps(got[r["id"]]) + "\n" for r in rows if r["id"] in got))
        print(json.dumps({"rows": len(rows), "status": Counter(g["status"] for g in got.values()), "missing": len(rows) - len(got)}))
        return
    behavior = {b["id"]: b for b in read_jsonl(a.behavior)}
    if a.step == "measure":
        report = measure(rows, read_jsonl(a.labels), behavior)
        shown = report["table"]
    else:
        reasons = screen(rows, rows, behavior)
        report = shown = {"rejected_by": dict(Counter(_layer(x) for r in reasons.values() for x in {y.split(":")[0]: y for y in r}.values())),
                          **recount(rows, reasons)}
        report = {**report, "reasons": {k: v for k, v in reasons.items() if v}}
    write_private(a.out, json.dumps(report, indent=1) + "\n")
    print(json.dumps(shown, indent=1))


if __name__ == "__main__":
    main()
