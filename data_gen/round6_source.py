"""Round 6 source rows: nvidia/OpenCodeInstruct (CC BY 4.0) -> filtered tasks with a frozen Swift training prompt.

Offline and $0. Rules only: no model writes or rewrites any text here, and source Python is parsed, never run. The rules
were written after reading the file's wording and before any task was drawn (configs/round6_step2_pilot.json).

    uv run --offline --no-sync --with torch --with transformers python -m data_gen.round6_source \\
        --rows data/synth/round6/source/score1.jsonl --out data/synth/round6/pilot
"""
from __future__ import annotations

import argparse
import ast
import concurrent.futures
import hashlib
import json
import os
import re
import warnings
from collections import Counter
from pathlib import Path

from data_gen.dedup import (
    MBPP_SWIFT_PATH, CorpusDedupIndex, HeldOutDedup, file_sha256, fingerprint_record)
from data_gen.py_to_swift import CLOSE, SwiftTask, Untranslatable, swift_literal, translate
from eval.benchmarks import ANY_FENCE_RE, HUMANEVAL_USER_TEMPLATE, SWIFTEVAL_USER_TEMPLATE, SYSTEM_PROMPT

REPO = Path(__file__).resolve().parents[1]
ROUND5 = REPO / "data/synth/round5/dataset/sft_train.jsonl"
FROZEN_CODE = ("data_gen/round6_source.py", "data_gen/py_to_swift.py", "data_gen/dedup.py", "eval/benchmarks.py")
SOURCE = "nvidia/OpenCodeInstruct"
MIN_ASSERTIONS, MIN_JUDGE, MIN_CHARS, MAX_CHARS = 3, 4, 40, 1500
DOC_SHARE = 40 / 85  # doc comment to plain request, 40 to 45

SAMPLE_RE = re.compile(
    r"\**\s*(?:Sample|Example) Inputs?\s*\d*\s*:?\s*\**:?\s*```[^\n]*\n(?P<given>.*?)```\s*"
    r"\**\s*(?:Sample|Example) Outputs?\s*\d*\s*:?\s*\**:?\s*```[^\n]*\n(?P<want>.*?)```", re.S | re.I)
CONSOLE_RE = re.compile(
    r"\b(?:first|second|third|next|last|single|one|following|subsequent|each|separate|new)\b[^.\n]{0,20}\blines?\b"
    r"|\blines? contain|\bprint(?:s|ed|ing)?\b|\bstd(?:in|out)\b|\bstandard (?:in|out)put\b|\bconsole\b|\bprograms?\b"
    r"|\bscripts?\b|\buser input\b|\btest cases?\b", re.I)
LOST_SAMPLE_RE = re.compile(r"\b(?:sample|example) (?:in|out)put|\bexamples? (?:above|below)\b"
                            r"|\b(?:above|below|following|given|provided) (?:examples?|samples?)\b", re.I)
PYTHON_ONLY_RE = re.compile(
    r"\brais(?:e|es|ed|ing)\b|\bexceptions?\b|\w+Error\b|\bthrows?\b|\bnumpy\b|\bpandas\b|\blambda\b|\bdecorators?\b"
    r"|\bgenerators?\b|\bcomprehensions?\b|\bimport\b|\bmodules?\b|\blibrar(?:y|ies)\b|\bclass(?:es)?\b|\bmethods?\b"
    r"|\bbuilt-?in\b|\bdef\b|\bdocstrings?\b|\btype hints?\b|\bin-?place\b|\bfiles?\b|\brandom\w*\b|\brecursion limit\b"
    r"|\bpython|\b(?:list|dict|tuple|set|optional|union)\[|\)\s*->|\{\s*(?:'[^']*'|\"[^\"]*\"|\d+)\s*:", re.I)
PLAIN_LIST_RE = re.compile(
    r"\b((?:linked|shopping|to-?do|check|mailing|waiting|price|guest|play|grocery|wish)[ -]|to |and |or )?(lists?)\b",
    re.I)
NAMED_RE = re.compile(r"\bfunction(?:,)?(?: named| called)? `(\w+)")
WORDS = {"None": "nil", "True": "true", "False": "false", "str": "String", "int": "Int", "bool": "Bool",
         "dict": "dictionary"}


class Dropped(ValueError):
    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(reason)


def _swift_list(m: re.Match) -> str:
    word = m.group(2)
    new = "array" + ("s" if word.lower() == "lists" else "")
    return m.group(0) if m.group(1) else (new.capitalize() if word[0].isupper() else new)


def swift_description(text: str, name: str) -> str:
    """The source description without its Python sample, in Swift words. Drops what a Swift function cannot match."""
    text = SAMPLE_RE.sub("", text).strip()
    if "```" in text or LOST_SAMPLE_RE.search(text):
        raise Dropped("code_left")
    if CONSOLE_RE.search(text):
        raise Dropped("console_io")
    text = re.sub(r"\bPython(?: ?3)?(?= (?:function|code|solution|implementation)\b)", "Swift", text)
    text = re.sub(r"\b(in|using) Python(?: ?3)?\b(?!')", r"\1 Swift", text)
    if PYTHON_ONLY_RE.search(text):
        raise Dropped("python_only")
    if any(n != name for n in NAMED_RE.findall(text)):
        raise Dropped("other_function")
    text = re.sub(r"\blen\((\w+(?:\[\w+\])*)\)", r"\1.count", text)
    text = re.sub(r"\b(" + "|".join(WORDS) + r")\b", lambda m: WORDS[m.group(1)], text)
    text = PLAIN_LIST_RE.sub(_swift_list, text)
    text = re.sub(r"\b([Aa])(?= arrays?\b)", r"\1n", text)
    text = re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]+\n", "\n", text)).strip()
    if not MIN_CHARS <= len(text) <= MAX_CHARS:
        raise Dropped("length")
    return text


# ---------------------------------------------------------------- samples

def _sample_args(block: str, task: SwiftTask) -> list[tuple]:
    """The argument values of each call a sample input shows, or [] when it is not plain Python."""
    try:
        body, values, calls = ast.parse(block.strip()).body, [], []
        for st in body:
            node = st.value if isinstance(st, (ast.Expr, ast.Assign)) else None
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "print" and node.args:
                node = node.args[0]
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == task.name:
                given = dict(zip((p for p, _ in task.params), map(ast.literal_eval, node.args)))
                given.update({k.arg: ast.literal_eval(k.value) for k in node.keywords})
                calls.append(tuple(given[p] for p, _ in task.params))
            else:
                values.append(ast.literal_eval(node))
    except (SyntaxError, ValueError, TypeError, KeyError, MemoryError, RecursionError):
        return []
    if calls:
        return calls if not values else []
    if len(values) == 1 and len(task.params) > 1 and isinstance(values[0], tuple):
        values = list(values[0])
    return [tuple(values)] if len(values) == len(task.params) else []


def _same(shown: str, value: object) -> bool:
    shown = shown.strip()
    if isinstance(value, str) and shown == value:
        return True
    try:
        got = ast.literal_eval(shown)
    except (SyntaxError, ValueError, TypeError, MemoryError, RecursionError):
        return False
    return got == value and isinstance(got, bool) == isinstance(value, bool)


def examples(text: str, task: SwiftTask, limit: int = 3) -> list[tuple[str, str]]:
    """The description's own samples as (Swift call, Swift result), only where one of the tests confirms them."""
    out = []
    for m in SAMPLE_RE.finditer(text):
        shown = _sample_args(m["given"], task)
        wants = [m["want"]] if len(shown) == 1 else m["want"].strip().splitlines()
        if len(wants) != len(shown):
            continue
        for args, want in zip(shown, wants):
            for case_args, expected in task.cases:
                if repr(args) == repr(case_args) and _same(want, expected):
                    out.append((task.call(args), swift_literal(expected, task.returns)))
                    break
    return list(dict.fromkeys(out))[:limit]


# ---------------------------------------------------------------- the training prompt

def render(text: str, task: SwiftTask, fmt: str) -> str:
    """The one place where a Round 6 training prompt is made. The screens, the teacher and the training rows share it."""
    body, shown = swift_description(text, task.name), examples(text, task)
    if fmt == "doc":
        lines = [x.rstrip() for x in body.replace("**", "").splitlines()]
        lines += [x for call, want in shown for x in (f">>> {call}", want)]
        doc = "\n".join(f"/// {x}".rstrip() for x in lines)
        return HUMANEVAL_USER_TEMPLATE.replace("{prompt}", f"{doc}\n{task.signature} {{\n\n}}")
    query = "\n\n".join([body, *(f"Example: `{call}` returns `{want}`." for call, want in shown)])
    return (SWIFTEVAL_USER_TEMPLATE.replace("{context_block}", "").replace("{entrypoint}", task.signature)
            .replace("{query}", query))


def prepare(r: dict) -> dict:
    """One source row as a pilot task, or Dropped(reason)."""
    tests = json.loads(r["unit_tests"])
    status = json.loads(r["tests_execution_status"])
    if float(r["average_test_score"] or 0) != 1 or len(status) != len(tests) or set(status) != {"pass"}:
        raise Dropped("test_status")
    if min(int(v["score"]) for v in json.loads(r["llm_judgement"]).values()) < MIN_JUDGE:
        raise Dropped("judge")
    if (m := ANY_FENCE_RE.search(r["output"])) is None:
        raise Dropped("no_code")
    code = m.group(1).strip()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            task = translate(code, tests)
    except Untranslatable as e:
        raise Dropped(f"swift:{e.reason}")
    if task.kept < MIN_ASSERTIONS:
        raise Dropped("few_assertions")
    if len({repr(want) for _, want in task.cases}) < 2:  # a constant answer would pass
        raise Dropped("same_result")
    fmt = "doc" if int(hashlib.sha256(r["id"].encode()).hexdigest()[:8], 16) / 2**32 < DOC_SHARE else "plain"
    return {"id": f"r6_{r['id']}", "source": SOURCE, "source_id": r["id"], "domain": r["domain"],
            "generation_algorithm": r["generation_algorithm"], "format": fmt, "name": task.name,
            "signature": task.signature, "user": render(r["input"], task, fmt), "tests": task.tests,
            "assertions": task.kept, "python": code}


# ---------------------------------------------------------------- screens

def as_row(task: dict, answer: str = "") -> dict:
    """The row shape that the Round 4 and 5 screens and the trainer read."""
    return {"id": task["id"], "family_id": task["id"], "source": SOURCE, "system": SYSTEM_PROMPT, "user": task["user"],
            "context": "", "entrypoint": task["signature"], "tests": task["tests"], "kind": "unit_assert",
            "train_only": True, **({"assistant": f"```swift\n{answer}\n```"} if answer else {})}


def public_flags(rows: list[dict]) -> dict[str, str]:
    dedup, out = HeldOutDedup(mbpp_path=MBPP_SWIFT_PATH), {}
    for r in rows:
        hit, why = dedup.check(r["user"], r.get("assistant", ""), context="", tests=r["tests"])
        if hit:
            out[r["id"]] = why
    return out


def detector_flags(rows: list[dict]) -> set[str]:
    from data_gen.round4_dataset_builder import detector_v2_violations
    from data_gen.round5_dataset import flagged_ids
    return flagged_ids(detector_v2_violations([], rows)[0])


def compared_tests(tests: str) -> str:
    """The calls and expected values only. The wrapper text we add to every test would make unrelated tasks look alike."""
    text = re.sub(r"\blet want: .*? = (?=.*; assert)", "", tests.replace(CLOSE, ""))
    return re.sub(r"\bcloseEnough\(|\bassert\(|\bdo \{|\.elementsEqual\(want\) \{ \$0 == \$1 \}| == want\)", " ", text)


def _fingerprint(r: dict):
    return fingerprint_record({**r, "tests": compared_tests(r["tests"])} if r.get("tests") else r, label=r["id"])


def unique_rows(tasks: list[dict], corpus: list[dict]) -> tuple[list[dict], dict[str, int]]:
    """Tasks in order, without near duplicates of the corpus or of an earlier kept task."""
    index, kept, reasons = CorpusDedupIndex(), [], Counter()
    for r in corpus:
        index.add_fingerprint(_fingerprint(r))
    for t in tasks:
        fp = _fingerprint(as_row(t, t.get("answer", "")))
        if hits := index.find_matches(fp):
            reasons[hits[0][1].split(":")[0]] += 1
        else:
            index.add_fingerprint(fp)
            kept.append(t)
    return kept, dict(reasons)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def write_private(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as f:
        f.write(text)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", type=Path, required=True, help="source rows with average_test_score 1, as JSON lines")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    source, drops, tasks = read_jsonl(a.rows), Counter(), []
    for i, r in enumerate(source):
        try:
            tasks.append({**prepare(r), "position": i})
        except Dropped as e:
            drops[e.reason] += 1
    rows = [as_row(t) for t in tasks]
    parts = [rows[i::3] for i in range(3)]
    with concurrent.futures.ProcessPoolExecutor(6) as pool:
        flags, found = pool.map(public_flags, parts), pool.map(detector_flags, parts)
        public, detector = {k: v for x in flags for k, v in x.items()}, set().union(*found)
    clear = [t for t in tasks if t["id"] not in public and t["id"] not in detector]
    kept, reasons = unique_rows(clear, read_jsonl(ROUND5))
    text = "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in kept)
    mix = lambda rs: {k: dict(Counter(r[k] for r in rs)) for k in ("domain", "generation_algorithm")}
    manifest = {
        "rows_sha256": file_sha256(a.rows), "code_sha256": {p: file_sha256(REPO / p) for p in FROZEN_CODE},
        "source_rows_with_score_1": len(source), "dropped": dict(drops.most_common()), "prepared": len(tasks),
        "public_overlap": len(public), "public_overlap_reasons": dict(Counter(w.split(":")[0] for w in public.values())),
        "detector_only": len(detector - set(public)), "clear_of_public": len(clear), "near_duplicates": reasons,
        "unique": len(kept),
        "unique_at_share_of_file": {str(s): sum(t["position"] < s * len(source) for t in kept) for s in (.25, .5, 1)},
        "mix": {"source": mix(source), "unique": {**mix(kept), "format": dict(Counter(t["format"] for t in kept))}},
        "unique_sha256": hashlib.sha256(text.encode()).hexdigest()}
    write_private(a.out / "unique.jsonl", text)
    write_private(a.out / "manifest.json", json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
