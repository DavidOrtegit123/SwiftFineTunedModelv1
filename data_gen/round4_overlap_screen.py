"""Offline denylist and all-hits evaluation-overlap screen (Round 4 §2, Opus step 2).

Strictly $0 and offline: reads local files only. It never generates, executes, scores or sends anything,
changes no frozen split rule and grants no clearance. It adds a *separate* screen beside the frozen
manifest and the legacy `HeldOutDedup` first-hit behavior.

Three independent layers, reported separately so detector recall is never confused with denylist coverage:

1. **Denylist** (known derived content): the 161 adjudicated substantive/partial content keys (and their
   copies, variants and families) are *excluded*; the equivalent-only keys are *quarantined*; both Evol
   feeds are excluded by default; translation or porting rows from any source are quarantined. Every
   reason is kept per key and the strongest restriction wins.
2. **All-hits detector**: every signal against every evaluation task across prompt, context, code, tests
   and lineage text. Hits are never masked by an earlier hit. Harness boilerplate is separated from task
   content, and an unresolved hit blocks clearance.
3. **Replay**: the detector runs with the denylist disabled against the 161 known keys to measure misses.

    python -m data_gen.round4_overlap_screen replay
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from data_gen.round4_split import derive_base_family_key

ROOT = Path(__file__).resolve().parents[1]
ADJ_PATH = ROOT / "data/synth/round4/checkpoint9_v3_he_contamination/adjudication.jsonl"
EXPORTS = ROOT / "data/synth/round3/swift_data_v3"
EVAL_FILES = {
    "humaneval": ROOT / "data/eval/humaneval_swift.jsonl",
    "swifteval": ROOT / "data/eval/swifteval/problems.jsonl",
    "baseline": ROOT / "data/eval/baseline_prompts.jsonl",
}
OUT_DIR = ROOT / "data/synth/round4/checkpoint10_offline_screen"
SPLITS = ("sft_train", "sft_val", "rl_problems")

RESTRICTION = {"none": 0, "needs_review": 1, "quarantined": 2, "excluded": 3}
EVOL_FEEDS = ("opc_evol_swift", "magicoder_evol_swift")
META_KEYS = {"system", "source", "category", "verified", "kind", "id", "teacher", "difficulty", "track",
             "pass_marker"}

WORD = re.compile(r"[a-z0-9_]+")
CALL = re.compile(r"\b([A-Za-z_]\w*)\s*\(")
ASSIGN = re.compile(r"\b([A-Za-z_]\w*)\s*=\s*(?:function\b|\(|async\b|lambda\b)")
# Definitions in any language: def f(, function f(, fn f(, fun f(, func f(, sub f, let f =, const f =.
XDEF = re.compile(r"\b(?P<kw>def|function|fn|fun|func|sub|proc|defn)\s+(?P<n>[A-Za-z_]\w*)")
XLANG_FENCE = re.compile(r"```\s*(python|py|java|javascript|js|typescript|ts|rust|go|cpp|c\+\+|c|csharp|c#|ruby|php|kotlin|scala)\b",
                         re.I)
TRANSLATION_RE = re.compile(
    r"\b(translate|translat(?:ed|ion)|port(?:ed|ing)?|convert(?:ed|ing)?|rewrite|rewritten|transpile)\b"
    r".{0,80}\b(from|to|into)\b.{0,40}\b(python|java|javascript|typescript|rust|go|c\+\+|c#|ruby|php|kotlin|swift)\b",
    re.I | re.S)
SIG = re.compile(r"func\s+(\w+)\s*\(([^)]*)\)")
COMMON = {
    "f", "add", "fib", "tri", "eat", "solve", "modp", "fib4", "fibfib", "strlen", "unique", "common",
    "median", "search", "digits", "encode", "encrypt", "compare", "maximum", "simplify", "histogram",
    "exchange", "intersection", "solution", "concatenate", "derivative", "factorize", "intersperse",
    "monotonic", "multiply", "longest", "pluck", "parse", "main", "test", "run", "sort", "sum", "max", "min",
}
SIM_THRESHOLD = 0.20  # recorded as a weak signal
SIM_BLOCK = 0.60      # similarity alone blocks (needs review) only from here; weaker is recorded
SIM_TOP = 3
MIN_EXT_LEN = 8
MIN_DOC_BLOCK = 3
MIN_SIM_TOKENS = 30  # shorter records give meaningless cosine values, so S_sim is skipped
MAX_LITERAL_ROWS = 15  # corpus frequency cap, applied by calibrate_literals
MAX_LIT_TASKS = 1  # a literal counts only if it identifies a single task across all evaluation files


def canon(name: str) -> str:
    return name.replace("_", "").lower()


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def strings_of(x: Any) -> list[str]:
    if isinstance(x, str):
        return [x]
    if isinstance(x, dict):
        return [s for v in x.values() for s in strings_of(v)]
    if isinstance(x, list):
        return [s for v in x for s in strings_of(v)]
    return []


def record_text(record: dict) -> str:
    """Every content string of a record (prompt, context, code, tests, nested problem), excluding metadata."""
    return "\n".join(s for k, v in record.items() if k not in META_KEYS for s in strings_of(v))


def lineage_text(record: dict) -> str:
    return " ".join(str(record.get(k) or "") for k in
                    ("id", "seed_id", "problem_id", "family_id", "base_family_id", "root_id", "parent_id",
                     "origin_id", "source_id"))


def lex5(words: list[str]) -> set[tuple[str, ...]]:
    out = set()
    for i in range(len(words) - 4):
        g = tuple(words[i:i + 5])
        if sum(1 for t in g if len(t) >= 3 and any(c.isalpha() for c in t)) >= 2:
            out.add(g)
    return out


def norm_lit(s: str) -> str:
    return re.sub(r"\s+", "", s.lower().replace("'", '"'))


# ---------------------------------------------------------------- evaluation tasks

def _labels(params: str) -> list[str]:
    return [canon(p.split(":")[0].split()[-1]) for p in params.split(",") if ":" in p and p.split(":")[0].split()]


def _doc_and_examples(prompt: str) -> tuple[str, str]:
    doc, skip = [], False
    ex = []
    for ln in prompt.splitlines():
        s = ln.strip()
        if not s.startswith("///"):
            continue
        ex.append(s)
        s = s[3:].strip()
        if skip:
            skip = False
            continue
        if s.startswith(">>>"):
            skip = True
            continue
        doc.append(s)
    return " ".join(doc), "\n".join(ex)


def _assert_lines(tests: str) -> str:
    """Task content of a test file. The shared harness (`func ==(…)`, runners, comparators) is dropped."""
    return "\n".join(ln for ln in tests.splitlines() if ln.strip().startswith(("assert", "XCTAssert", "if ")))


def _round_number(n: str) -> bool:
    """Powers of ten and sequential or repeated digits are coincidence-prone, not distinctive."""
    return bool(re.fullmatch(r"10*|(\d)\1+", n)) or n in "0123456789012345678909876543210"


def _literals(*sources: str) -> set[str]:
    lits: set[str] = set()
    for src in sources:
        for a in re.findall(r"\[[^\[\]]*\]", src):
            if a.count(",") >= 4 and len(norm_lit(a)) >= 12:
                lits.add(norm_lit(a))
        for q in re.findall(r'"((?:[^"\\]|\\.)*)"', src):
            if len(q) >= 6:
                lits.add(norm_lit('"' + q + '"'))
        for n in re.findall(r"(?<![\w.])\d{5,}(?![\w.])", src):
            if not _round_number(n):
                lits.add(n)
    return lits


def load_eval_tasks(files: dict[str, Path] | None = None) -> tuple[list[dict], list[str]]:
    """Return (tasks, missing_files). A missing file is reported, never silently skipped."""
    files = files or EVAL_FILES
    tasks: list[dict] = []
    missing: list[str] = []
    for bench, path in files.items():
        if not Path(path).is_file():
            missing.append(str(path))
            continue
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if bench == "humaneval":
                m = SIG.search(r["prompt"])
                if not m:
                    continue
                doc, ex = _doc_and_examples(r["prompt"])
                tests = _assert_lines(r["tests"])
                tasks.append({
                    "bench": "humaneval", "task": r["name"], "id": r["name"], "entry": m.group(1),
                    "params": _labels(m.group(2)), "doc": doc, "lits": _literals(ex, tests),
                    "body": r["prompt"],
                })
            elif bench == "swifteval":
                ent = SIG.search(r.get("entrypoint") or "")
                tasks.append({
                    "bench": "swifteval", "task": f"SwiftEval_{r['id']}", "id": str(r["id"]),
                    "entry": ent.group(1) if ent else "", "params": _labels(ent.group(2)) if ent else [],
                    "doc": r.get("query") or "", "lits": _literals(_assert_lines(r.get("tests") or ""), r.get("tests") or ""),
                    "body": "\n".join([r.get("query") or "", r.get("context") or "", r.get("entrypoint") or ""]),
                })
            else:  # baseline_prompts: rendered prompt text; contributes verbatim-containment only
                tasks.append({
                    "bench": "baseline", "task": f"baseline_{r.get('benchmark')}_{r.get('problem_id')}",
                    "id": str(r.get("problem_id")), "entry": "", "params": [], "doc": "", "lits": set(),
                    "body": r.get("user", ""),
                })
    return tasks, missing


def prepare_tasks(tasks: list[dict]) -> dict:
    """Derive per-task match data and corpus-level distinctiveness (docstring n-grams, literals)."""
    for t in tasks:
        t["entry_canon"] = canon(t["entry"]) if t["entry"] else ""
        t["doc5"] = lex5(WORD.findall(t["doc"].lower()))
        body_tokens = WORD.findall(t["body"].lower())
        t["tf"] = Counter(body_tokens)
        t["body_norm"] = norm_lit(t["body"])
    df5 = Counter(g for t in tasks for g in t["doc5"])
    for t in tasks:
        t["doc5"] = {g for g in t["doc5"] if df5[g] < 3}
    lit_tasks = defaultdict(set)
    for t in tasks:
        for lit in t["lits"]:
            lit_tasks[lit].add(t["task"])
    for t in tasks:
        t["lits"] = {lit for lit in t["lits"] if len(lit_tasks[lit]) <= MAX_LIT_TASKS}
    n_docs = len(tasks)
    dfw = Counter(w for t in tasks for w in t["tf"])
    idf = {w: math.log((1 + n_docs) / (1 + c)) + 1.0 for w, c in dfw.items()}
    for t in tasks:
        vec = {w: c * idf[w] for w, c in t["tf"].items()}
        t["vec"] = vec
        t["vec_norm"] = math.sqrt(sum(v * v for v in vec.values())) or 1.0
    by_canon = defaultdict(list)
    for t in tasks:
        if t["entry_canon"]:
            by_canon[t["entry_canon"]].append(t)
    return {"tasks": tasks, "by_canon": by_canon, "idf": idf}


def calibrate_literals(prep: dict, texts: Iterable[str]) -> int:
    """Drop literals present in more than MAX_LITERAL_ROWS distinct reference texts (corpus-common values)."""
    all_lits = {lit for t in prep["tasks"] for lit in t["lits"]}
    freq: Counter = Counter()
    for tx in texts:
        nt = norm_lit(tx)
        for lit in all_lits:
            if lit in nt:
                freq[lit] += 1
    common = {lit for lit in all_lits if freq[lit] > MAX_LITERAL_ROWS}
    for t in prep["tasks"]:
        t["lits"] = {lit for lit in t["lits"] if lit not in common}
    return len(common)


# ---------------------------------------------------------------- all-hits detector

def detect_hits(record: dict, prep: dict) -> list[dict]:
    """Every (task, signal set) hit for one record. No signal masks another and no hit stops the scan."""
    text = record_text(record)
    lineage = lineage_text(record)
    low = text.lower()
    words = WORD.findall(low)
    words5 = lex5(words)
    nt = norm_lit(text)
    calls: dict[str, list[int]] = {}
    for m in CALL.finditer(text):
        calls.setdefault(canon(m.group(1)), []).append(m.end())
    for m in ASSIGN.finditer(text):
        calls.setdefault(canon(m.group(1)), []).append(m.end())
    defs: dict[str, set[str]] = defaultdict(set)
    for m in XDEF.finditer(text):
        defs[canon(m.group("n"))].add(m.group("kw"))
    names = set(calls) | set(defs)
    per_task: dict[str, dict] = defaultdict(dict)

    def seg_params(ends: list[int]) -> set[str]:
        out: set[str] = set()
        for e in ends:
            out |= {canon(w) for w in re.findall(r"[A-Za-z_]\w*", text[e:e + 200].split(")")[0])}
        return out

    tasks = prep["tasks"]
    for t in tasks:
        sig: dict[str, Any] = per_task[t["task"]]
        ec = t["entry_canon"]
        if ec:
            if ec in names:
                if ec not in COMMON:
                    sig["S_name"] = True
                else:
                    sig["S_name_common"] = True
                if ec in defs:
                    sig["S_xdef"] = sorted(defs[ec])
                if t["params"] and any(len(p) >= 3 for p in t["params"]):
                    segs = seg_params(calls.get(ec, []))
                    if all(p in segs for p in t["params"]):
                        sig["S_sig"] = True
            elif len(ec) >= MIN_EXT_LEN and t["params"] and any(len(p) >= 3 for p in t["params"]):
                for n in names:
                    if ec in n and n != ec:
                        segs = seg_params(calls.get(n, []))
                        if all(p in segs for p in t["params"]):
                            sig["S_ext"] = n
                            break
        d = len(words5 & t["doc5"])
        if d >= 2:
            sig["S_doc"] = d  # 2 is recorded as weak; medium from MIN_DOC_BLOCK
        shared = sorted(lit for lit in t["lits"] if lit in nt)
        if shared:
            sig["S_lit"] = shared[:5]
        if t["bench"] == "baseline" and len(t["body_norm"]) >= 80 and t["body_norm"] in nt:
            sig["S_verbatim"] = True
        elif t["bench"] != "baseline" and len(t["body_norm"]) >= 120 and t["body_norm"] in nt:
            sig["S_verbatim"] = True
        if lineage and t["bench"] == "humaneval" and re.search(rf"humaneval[_\- ]?{t['id'].split('_')[1]}\b", lineage.lower()):
            sig["S_lineage"] = True
    # TF-IDF cosine, top-k per record across tasks
    tf = Counter(words)
    idf = prep["idf"]
    vec = {w: c * idf[w] for w, c in tf.items() if w in idf}
    vnorm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
    sims = []
    for t in tasks:
        if t["bench"] == "baseline" or len(words) < MIN_SIM_TOKENS:
            continue
        dot = sum(v * t["vec"].get(w, 0.0) for w, v in vec.items())
        sims.append((dot / (vnorm * t["vec_norm"]), t["task"]))
    for s, name in sorted(sims, reverse=True)[:SIM_TOP]:
        if s >= SIM_THRESHOLD:
            per_task[name]["S_sim"] = round(s, 3)
    return [{"task": name, "signals": sig} for name, sig in per_task.items() if sig]


def hit_tiers(signals: dict) -> str:
    """strong: signature, extended name, verbatim, lineage, two literals, or name plus docstring.
    medium: a distinctive name, docstring n-grams, one literal, or high similarity alone.
    weak: common-word names, foreign definitions of common names, or low similarity alone.
    Medium and strong hits need review; weak hits are recorded but do not block on their own."""
    lits = len(signals.get("S_lit", ()))
    if (any(k in signals for k in ("S_sig", "S_ext", "S_verbatim", "S_lineage")) or lits >= 2
            or ("S_name" in signals and signals.get("S_doc", 0) >= 2)):
        return "strong"
    if ("S_name" in signals or signals.get("S_doc", 0) >= MIN_DOC_BLOCK or lits == 1 or signals.get("S_sim", 0) >= SIM_BLOCK):
        return "medium"
    return "weak"


# ---------------------------------------------------------------- denylist

def load_adjudication(path: Path = ADJ_PATH) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


REVIEW_PATH = OUT_DIR / "swifteval_identifier_review.json"


def load_reviews(path: Path = REVIEW_PATH) -> list[dict]:
    return json.loads(path.read_text())["reviews"] if path.is_file() else []


def build_denylist(adjudication: list[dict], reviews: list[dict] | None = None) -> dict:
    """Per content key: all reasons and the strongest restriction (excluded > quarantined).

    `reviews` are separate SwiftEval and identifier-hit verdicts. Only a quarantine verdict adds a restriction.
    """
    keys: dict[str, dict] = {}

    def add(ck: str, level: str, reason: dict) -> None:
        e = keys.setdefault(ck, {"restriction": "none", "reasons": []})
        e["reasons"].append(reason)
        if RESTRICTION[level] > RESTRICTION[e["restriction"]]:
            e["restriction"] = level

    for r in adjudication:
        eq = r["equivalent"] in (True, "True", "1", 1)
        unc = r["uncertain"] in (True, "True", "1", 1)
        if r["class"] in ("substantive", "partial"):
            add(r["content_key"], "excluded", {"kind": "derived", "class": r["class"], "he": r["he"],
                                              "uncertain": bool(unc), "split": r["split"]})
        elif r["class"] == "generic" and eq:
            add(r["content_key"], "quarantined", {"kind": "equivalent_only", "he": r["he"], "split": r["split"]})
    for rv in reviews or []:
        if rv["restriction"] in ("quarantined", "excluded"):
            add(rv["content_key"], rv["restriction"], {"kind": "swifteval_review", "reason": rv["audit_reason"],
                                                       "uncertain": bool(rv.get("uncertain"))})
    ex = sorted(k for k, v in keys.items() if v["restriction"] == "excluded")
    qu = sorted(k for k, v in keys.items() if v["restriction"] == "quarantined")
    return {"keys": keys, "excluded": ex, "quarantined": qu}


def is_translation_row(record: dict) -> bool:
    user = str(record.get("user") or record.get("prompt") or record.get("instruction") or "")
    asst = str(record.get("assistant") or "")
    return bool(TRANSLATION_RE.search(user[:1500])) or bool(XLANG_FENCE.search(user + "\n" + asst))


def families_of(rows: Iterable[tuple[dict, str]]) -> dict[str, set[str]]:
    fam = defaultdict(set)
    for record, ck in rows:
        fam[derive_base_family_key(record)].add(ck)
    return fam


def classify_record(record: dict, content_key: str, family: str, deny: dict, deny_families: dict[str, str],
                    prep: dict, *, use_denylist: bool = True, use_feeds: bool = True) -> dict:
    reasons: list[dict] = []
    restriction = "none"

    def upd(level: str, why: dict) -> None:
        nonlocal restriction
        reasons.append(why)
        if RESTRICTION[level] > RESTRICTION[restriction]:
            restriction = level

    if use_denylist:
        e = deny["keys"].get(content_key)
        if e:
            upd(e["restriction"], {"layer": "denylist_key", "detail": [x["kind"] for x in e["reasons"]]})
        if family in deny_families:
            upd(deny_families[family], {"layer": "denylist_family", "family": family})
    if use_feeds:
        if str(record.get("source")) in EVOL_FEEDS:
            upd("excluded", {"layer": "evol_feed", "source": record.get("source")})
        if is_translation_row(record):
            upd("quarantined", {"layer": "translation_gate"})
    hits = detect_hits(record, prep)
    tiers = [hit_tiers(h["signals"]) for h in hits]
    blocking = [h for h, tier in zip(hits, tiers) if tier != "weak"]
    if blocking:
        upd("needs_review", {"layer": "detector", "tasks": [h["task"] for h in blocking],
                             "tiers": sorted({hit_tiers(h["signals"]) for h in blocking})})
    return {"restriction": restriction, "reasons": reasons, "hits": hits}


# ---------------------------------------------------------------- corpus screen and replay

def load_rows(exports: Path = EXPORTS) -> tuple[list[dict], list[str]]:
    from data_gen.round4_v3_exposure_audit import normalize_export_row
    rows, missing = [], []
    for sp in SPLITS:
        p = exports / f"{sp}.jsonl"
        if not p.is_file():
            missing.append(str(p))
            continue
        for i, line in enumerate(p.read_text().splitlines()):
            row = json.loads(line)
            ck = normalize_export_row(row, split=sp, row_index=i)["content_key"]
            rows.append({"split": sp, "row_index": i, "row": row, "content_key": ck,
                         "family": derive_base_family_key(row)})
    return rows, missing


def screen_corpus(rows: list[dict], deny: dict, prep: dict, *, use_denylist: bool = True,
                  use_feeds: bool = True) -> list[dict]:
    fam_level: dict[str, str] = {}
    if use_denylist:
        for r in rows:
            e = deny["keys"].get(r["content_key"])
            if e and e["restriction"] == "excluded":
                fam_level[r["family"]] = "excluded"
            elif e and fam_level.get(r["family"]) != "excluded":
                fam_level.setdefault(r["family"], "quarantined")
    out = []
    for r in rows:
        res = classify_record(r["row"], r["content_key"], r["family"], deny, fam_level, prep,
                              use_denylist=use_denylist, use_feeds=use_feeds)
        out.append({"split": r["split"], "row_index": r["row_index"], "content_key": r["content_key"],
                    "family": r["family"], "source": r["row"].get("source"), **res})
    return out


def replay(rows: list[dict], adjudication: list[dict], prep: dict, reviews: list[dict] | None = None) -> dict:
    """Detector misses (denylist and feeds off) separate from denylist coverage and combined escapes."""
    deny = build_denylist(adjudication, reviews)
    derived = set(deny["excluded"])
    equiv_only = set(deny["quarantined"])
    adj_task = defaultdict(set)
    for a in adjudication:
        if a["class"] in ("substantive", "partial"):
            adj_task[a["content_key"]].add(a["he"])
    off = screen_corpus(rows, deny, prep, use_denylist=False, use_feeds=False)
    by_ck = defaultdict(list)
    for r in off:
        by_ck[r["content_key"]].append(r)

    def found(ck: str, tasks: set[str]) -> tuple[bool, bool]:
        any_hit = exact = False
        for r in by_ck.get(ck, []):
            for h in r["hits"]:
                any_hit = True
                if h["task"] in tasks:
                    exact = True
        return any_hit, exact

    blocking_keys = sum(1 for ck in derived if any(hit_tiers(h["signals"]) != "weak"
                                                    for r in by_ck.get(ck, []) for h in r["hits"]))
    misses_any, misses_task = [], []
    tier_counts = Counter()
    for ck in sorted(derived):
        a, e = found(ck, adj_task[ck])
        if not a:
            misses_any.append(ck)
        if not e:
            misses_task.append(ck)
        for r in by_ck.get(ck, [])[:1]:
            hit = next((h for h in r["hits"] if h["task"] in adj_task[ck]), None)
            tier_counts[hit_tiers(hit["signals"]) if hit else "miss"] += 1
    # Denylist coverage: every row for a derived key (copies) and every family sibling is excluded.
    on = screen_corpus(rows, deny, prep, use_denylist=True, use_feeds=True)
    derived_rows = [r for r in on if r["content_key"] in derived]
    cover_rows = sum(1 for r in derived_rows if r["restriction"] == "excluded")
    equiv_rows = [r for r in on if r["content_key"] in equiv_only and r["content_key"] not in derived]
    equiv_ok = sum(1 for r in equiv_rows if RESTRICTION[r["restriction"]] >= RESTRICTION["quarantined"])
    fam_derived = {r["family"] for r in derived_rows}
    fam_rows = [r for r in on if r["family"] in fam_derived]
    fam_ok = sum(1 for r in fam_rows if r["restriction"] == "excluded")
    # Feed/translation layers alone (no denylist) against derived rows.
    feeds_only = screen_corpus([r for r in rows if r["content_key"] in derived], deny, prep,
                               use_denylist=False, use_feeds=True)
    feed_caught = sum(1 for r in feeds_only if RESTRICTION[r["restriction"]] >= RESTRICTION["quarantined"]
                      and any(x["layer"] in ("evol_feed", "translation_gate") for x in r["reasons"]))
    src_all = Counter(r["source"] for r in derived_rows)
    escapes = [r for r in derived_rows if r["restriction"] != "excluded"]
    return {
        "derived_keys": len(derived), "equivalent_only_keys": len(equiv_only),
        "detector_only": {
            "denylist": "off", "evol_feeds": "off",
            "keys_with_any_hit": len(derived) - len(misses_any),
            "keys_with_hit_on_adjudicated_task": len(derived) - len(misses_task),
            "misses_no_hit": sorted(misses_any), "misses_wrong_or_no_task": sorted(misses_task),
            "recall_any_hit": round((len(derived) - len(misses_any)) / len(derived), 4),
            "keys_blocking_tier_hit": blocking_keys, "recall_blocking_tier": round(blocking_keys / len(derived), 4),
            "rows_blocking_tier_total": sum(1 for r in off if any(hit_tiers(h["signals"]) != "weak" for h in r["hits"])),
            "recall_adjudicated_task": round((len(derived) - len(misses_task)) / len(derived), 4),
            "tier_of_adjudicated_hit": dict(tier_counts),
        },
        "denylist_coverage": {
            "derived_rows": len(derived_rows), "excluded": cover_rows,
            "equivalent_only_rows": len(equiv_rows), "equivalent_quarantined_or_stronger": equiv_ok,
            "family_sibling_rows": len(fam_rows), "family_rows_excluded": fam_ok,
        },
        "feeds_and_translation_alone": {"derived_rows_caught": feed_caught, "derived_rows": len(derived_rows),
                                        "derived_rows_by_source": dict(src_all)},
        "combined": {"escapes": len(escapes), "escape_keys": sorted({r["content_key"] for r in escapes})},
        "all_rows": {
            "rows": len(on),
            "by_restriction": dict(Counter(r["restriction"] for r in on)),
            "needs_review_rows": sum(1 for r in on if r["restriction"] == "needs_review"),
        },
    }


# ---------------------------------------------------------------- Round 4 candidate screen

R4_STATUS_DIR = ROOT / "data/synth/round4/checkpoint9_v3_exposure_full"
R4_CONTENT_FIELDS = ("id", "family_id", "root_id", "source", "system", "user", "context", "assistant", "tests",
                     "problem", "prompt")
PRIOR_ORDER = {"kept": 0, "quarantined": 1, "blocked_v3_exposure": 2, "excluded": 3}


def r4_content(row: dict) -> dict:
    """Content and lineage fields only: hashes, timestamps and queue metadata never reach the detector."""
    return {k: row[k] for k in R4_CONTENT_FIELDS if row.get(k) not in (None, "")}


def load_round4_status(status_dir: Path = R4_STATUS_DIR) -> tuple[dict[str, str], set[str]]:
    """Verified family map (kept/quarantined/excluded) plus the newly affected v3-exposure families."""
    fs, ar = status_dir / "family_status.json", status_dir / "audit_result.json"
    if not fs.is_file() or not ar.is_file():
        raise SystemExit(f"missing inputs, no clearance: {[str(p) for p in (fs, ar) if not p.is_file()]}")
    newly = set(json.loads(ar.read_text())["affected_round4_families"]["newly_affected_surviving_family_ids"])
    return json.loads(fs.read_text()), newly


def screen_round4(sft_rows: list[dict], rl_rows: list[dict], family_status: dict[str, str], newly_affected: set[str],
                  deny: dict, prep: dict) -> dict:
    """Apply all three layers to every Round 4 SFT and RL row, then aggregate per family.

    A family's screen restriction is the strongest of its members'. Its final status is the stronger of the prior
    status and the screen result; prior blocks are never downgraded. Unknown families or unpaired rows stop the run.
    """
    from data_gen.round4_v3_exposure_audit import normalize_export_row
    sft_ids, rl_ids = [r["id"] for r in sft_rows], [r["id"] for r in rl_rows]
    if sorted(sft_ids) != sorted(rl_ids) or len(set(sft_ids)) != len(sft_ids):
        raise SystemExit("missing inputs, no clearance: Round 4 SFT and RL rows are not one-to-one by id")
    unknown = sorted({r["family_id"] for r in sft_rows + rl_rows} - set(family_status))
    if unknown:
        raise SystemExit(f"missing inputs, no clearance: families without verified status {unknown[:5]}")

    deny_fams: dict[str, str] = {}  # v3 family keys never coincide with Round 4 ids; kept for symmetry
    rows_out = []
    for split, rows in (("sft", sft_rows), ("rl", rl_rows)):
        for i, row in enumerate(rows):
            rec = r4_content(row)
            ck = normalize_export_row(row, split="sft_train" if split == "sft" else "rl_problems",
                                      row_index=i)["content_key"]
            res = classify_record(rec, ck, row["family_id"], deny, deny_fams, prep)
            rows_out.append({"id": row["id"], "split": split, "family": row["family_id"], "content_key": ck,
                             "source": row.get("source"), "track": row.get("track"), **res})

    fams: dict[str, dict] = {}
    for fam, prior in family_status.items():
        members = [r for r in rows_out if r["family"] == fam]
        if not members:
            continue
        p = "blocked_v3_exposure" if fam in newly_affected and PRIOR_ORDER[prior] < 2 else prior
        scr = max((r["restriction"] for r in members), key=RESTRICTION.__getitem__)
        hit = [r for r in members if r["restriction"] != "none"]
        tasks = sorted({t for r in hit for x in r["reasons"] if x["layer"] == "detector" for t in x["tasks"]})
        final = p if PRIOR_ORDER[p] >= 2 else (
            "excluded" if scr == "excluded" else "quarantined" if scr == "quarantined" or p == "quarantined"
            else "needs_review" if scr == "needs_review" else "kept")
        fams[fam] = {"prior": prior, "prior_effective": p, "screen_restriction": scr, "final": final,
                     "members_hit": sorted({r["id"] for r in hit}), "tasks": tasks,
                     "track": members[0]["track"]}
    surviving = {f: v for f, v in fams.items() if PRIOR_ORDER[v["prior_effective"]] < 2}
    return {
        "clearance_granted": False,
        "rows": rows_out,
        "families": fams,
        "summary": {
            "rows": len(rows_out), "pairs": len(sft_rows), "families": len(fams),
            "prior_effective": dict(Counter(v["prior_effective"] for v in fams.values())),
            "surviving_families_screened": len(surviving),
            "surviving_by_screen": dict(Counter(v["screen_restriction"] for v in surviving.values())),
            "final": dict(Counter(v["final"] for v in fams.values())),
            "rows_by_restriction": dict(Counter(r["restriction"] for r in rows_out)),
            "denylist_key_matches": sum(1 for r in rows_out if r["content_key"] in deny["keys"]),
        },
    }


R4_REVIEW_PATH = OUT_DIR / "round4_screen_review.json"


def apply_round4_review(rep: dict, reviews: list[dict]) -> dict:
    """Resolve detector-only restrictions whose every (row, task) hit has a false-positive verdict.

    Feed, translation and denylist restrictions are never resolved here. A missing, uncertain or non-false-positive
    verdict leaves the family at `needs_review`. Prior blocks are untouched, and clearance is never granted.
    """
    fp = {(r["id"], r["task"]) for r in reviews if r["verdict"] == "false_positive" and not r.get("uncertain")}
    by_fam = defaultdict(list)
    for r in rep["rows"]:
        by_fam[r["family"]].append(r)
    open_fams = []
    for fam, v in rep["families"].items():
        v["after_review"] = v["final"]
        if v["screen_restriction"] == "none" or PRIOR_ORDER[v["prior_effective"]] >= 2:
            continue
        hits = [(r["id"], t) for r in by_fam[fam] for x in r["reasons"] if x["layer"] == "detector" for t in x["tasks"]]
        other = [x for r in by_fam[fam] for x in r["reasons"] if x["layer"] != "detector"]
        v["screen_resolved"] = bool(hits) and not other and all(h in fp for h in hits)
        if v["screen_resolved"]:
            v["after_review"] = v["prior_effective"]
        else:
            open_fams.append(fam)
    rep["summary"]["after_review"] = dict(Counter(v["after_review"] for v in rep["families"].values()))
    rep["summary"]["open_review_families"] = sorted(open_fams)
    rep["clearance_granted"] = False
    return rep


def _prepare_detector() -> tuple[list[dict], dict, list[dict], int]:
    adj = load_adjudication()
    rows, miss = load_rows()
    tasks, miss_eval = load_eval_tasks()
    if miss or miss_eval:
        raise SystemExit(f"missing inputs, no clearance: {miss + miss_eval}")
    prep = prepare_tasks(tasks)
    uniq = {r["content_key"]: record_text(r["row"]) for r in rows}
    dropped = calibrate_literals(prep, uniq.values())
    return adj, prep, rows, dropped


def main_round4() -> None:
    from data_gen.round4_training_decision import validate_training_supply_decision
    adj, prep, _rows, dropped = _prepare_detector()
    status, newly = load_round4_status()
    prev = validate_training_supply_decision(check_overlaps=False)
    deny = build_denylist(adj, load_reviews())
    rep = screen_round4(prev["all_sft_rows"], prev["all_rl_rows"], status, newly, deny, prep)
    reviews = json.loads(R4_REVIEW_PATH.read_text())["reviews"] if R4_REVIEW_PATH.is_file() else []
    apply_round4_review(rep, reviews)
    rep["calibration"] = {"common_literals_dropped": dropped, "max_literal_rows": MAX_LITERAL_ROWS}
    rep["inputs"] = {"family_status_sha256": sha((R4_STATUS_DIR / "family_status.json").read_text()),
                     "training_supply_decision_sha256": prev["training_supply_decision_sha256"]}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "round4_screen.json").write_text(json.dumps(rep, indent=1, sort_keys=True, default=sorted) + "\n")
    print(json.dumps(rep["summary"], indent=1, sort_keys=True))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["replay", "round4"])
    if ap.parse_args().command == "round4":
        return main_round4()
    adj, prep, rows, dropped = _prepare_detector()
    uniq = {r["content_key"]: record_text(r["row"]) for r in rows}
    reviews = load_reviews()
    rep = replay(rows, adj, prep, reviews)
    rep["calibration"] = {"common_literals_dropped": dropped, "max_literal_rows": MAX_LITERAL_ROWS,
                          "unique_contents": len(uniq)}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "replay.json").write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in rep.items()}, indent=1, sort_keys=True)[:6000])


if __name__ == "__main__":
    main()
