"""Round 4 §2 detector-variant comparison (offline, $0). Never authoritative and never clears anything.

Follows the clearance review's detector section: the checkpoint 10 screen in `round4_overlap_screen` stays the
authoritative detector and is not modified. This module builds a separate version with two optional changes and
compares exact lost and gained hits on both saved corpora (v3 exports and the Round 4 candidates):

* `label_only`   - `S_sig` / `S_ext` compare evaluation parameter labels only against identifiers in label
                   position: text before the first `:` or `=` of each top-level comma piece of the call segment.
                   Type names and argument values after a colon no longer count, so `parse(_ raw: String)` stops
                   matching a `parse(string:)` label while `parse(string: json)` still matches.
* `array_filter` - evaluation literals that are simple integer arrays (all elements equal, or consecutive with
                   step +1 or -1) are dropped before distinctiveness counting and calibration, like the existing
                   `_round_number` filter for bare numbers. Distinctive arrays are kept.

Variants: baseline (neither), label_only, array_filter, both. The baseline must reproduce the authoritative
detector exactly on every record and must equal the checkpoint 10 Round 4 hits and replay counts, or the run stops.
Calibration (MAX_LITERAL_ROWS on the v3 unique contents) and every threshold are unchanged.

Usage: `uv run python -m data_gen.round4_detector_variants` writes `checkpoint12_detector_variants/`.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from data_gen import round4_overlap_screen as scr
from data_gen.round4_overlap_screen import (
    ASSIGN, CALL, COMMON, MIN_DOC_BLOCK, MIN_EXT_LEN, MIN_SIM_TOKENS, SIM_THRESHOLD, SIM_TOP, WORD, XDEF,
    canon, hit_tiers, lex5, lineage_text, norm_lit, record_text,
)

ROOT = scr.ROOT
CP10 = ROOT / "data/synth/round4/checkpoint10_offline_screen"
CP10_MANIFEST_SHA256 = "76bf1120e1cb82935038a188d8bcdef2057e0987561b6c23ace26285ba626e37"
OUT_DIR = ROOT / "data/synth/round4/checkpoint12_detector_variants"
VARIANTS: dict[str, tuple[bool, bool]] = {  # name -> (label_only, array_filter)
    "baseline": (False, False),
    "label_only": (True, False),
    "array_filter": (False, True),
    "both": (True, True),
}
DERIVED_CLASSES = ("substantive", "partial")
INT_ARRAY = re.compile(r"\[(-?\d+(?:,-?\d+)*)\]")


# ---------------------------------------------------------------- the two candidate changes

def is_simple_int_array(lit: str) -> bool:
    """True for a normalized literal like `[0,1,2,3,4,5]`, `[7,6,5,4,3]` or `[0,0,0,0,0,0]`."""
    m = INT_ARRAY.fullmatch(lit)
    if not m:
        return False
    xs = [int(x) for x in m.group(1).split(",")]
    if len(xs) < 2:
        return False
    diffs = {b - a for a, b in zip(xs, xs[1:])}
    return diffs in ({0}, {1}, {-1})


def filter_simple_arrays(tasks: list[dict]) -> int:
    """Drop simple integer-array literals from every task. Returns the number of (task, literal) entries dropped."""
    n = 0
    for t in tasks:
        keep = {lit for lit in t["lits"] if not is_simple_int_array(lit)}
        n += len(t["lits"]) - len(keep)
        t["lits"] = keep
    return n


def _strip_nested(s: str) -> str:
    """Remove `<…>`, `[…]` and `{…}` contents so generic and collection types do not split on their commas."""
    prev = None
    while prev != s:
        prev = s
        s = re.sub(r"<[^<>]*>|\[[^\[\]]*\]|\{[^{}]*\}", " ", s)
    return s


def label_identifiers(segment: str) -> set[str]:
    """Identifiers in label position: before the first `:` or `=` of each top-level comma piece."""
    out: set[str] = set()
    for piece in _strip_nested(segment).split(","):
        head = re.split(r"[:=]", piece, maxsplit=1)[0]
        out |= {canon(w) for w in re.findall(r"[A-Za-z_]\w*", head)}
    return out


# ---------------------------------------------------------------- variant detector

def detect_hits_variant(record: dict, prep: dict, *, label_only: bool) -> list[dict]:
    """Copy of `round4_overlap_screen.detect_hits` with the label-only option. With `label_only=False` it must
    return exactly what the authoritative detector returns (checked on every record of both corpora)."""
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
            seg = text[e:e + 200].split(")")[0]
            if label_only:
                out |= label_identifiers(seg)
            else:
                out |= {canon(w) for w in re.findall(r"[A-Za-z_]\w*", seg)}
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
            sig["S_doc"] = d
        shared = sorted(lit for lit in t["lits"] if lit in nt)
        if shared:
            sig["S_lit"] = shared[:5]
        if t["bench"] == "baseline" and len(t["body_norm"]) >= 80 and t["body_norm"] in nt:
            sig["S_verbatim"] = True
        elif t["bench"] != "baseline" and len(t["body_norm"]) >= 120 and t["body_norm"] in nt:
            sig["S_verbatim"] = True
        if lineage and t["bench"] == "humaneval" and re.search(rf"humaneval[_\- ]?{t['id'].split('_')[1]}\b", lineage.lower()):
            sig["S_lineage"] = True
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


def build_prep(calibration_texts: list[str], *, array_filter: bool) -> tuple[dict, dict]:
    """Evaluation tasks with the same calibration as checkpoint 10; the array filter runs before it."""
    tasks, missing = scr.load_eval_tasks()
    if missing:
        raise SystemExit(f"missing inputs, no clearance: {missing}")
    dropped_arrays = filter_simple_arrays(tasks) if array_filter else 0
    prep = scr.prepare_tasks(tasks)
    common = scr.calibrate_literals(prep, calibration_texts)
    return prep, {"simple_array_literals_dropped": dropped_arrays, "common_literals_dropped": common,
                  "max_literal_rows": scr.MAX_LITERAL_ROWS,
                  "task_literals_after_calibration": sum(len(t["lits"]) for t in prep["tasks"])}


# ---------------------------------------------------------------- comparison helpers

def blocking(hits: list[dict]) -> dict[str, dict]:
    """task -> {tier, signals} for medium and strong hits."""
    out = {}
    for h in hits:
        tier = hit_tiers(h["signals"])
        if tier != "weak":
            out[h["task"]] = {"tier": tier, "signals": h["signals"]}
    return out


def diff_hits(base: dict[str, dict], var: dict[str, dict]) -> dict[str, list]:
    """Per row: lost and gained blocking tasks, tier changes and lost signals on retained hits."""
    lost = sorted(set(base) - set(var))
    gained = sorted(set(var) - set(base))
    tier_changed, sig_lost = [], []
    for t in sorted(set(base) & set(var)):
        if base[t]["tier"] != var[t]["tier"]:
            tier_changed.append([t, base[t]["tier"], var[t]["tier"]])
        gone = sorted(set(base[t]["signals"]) - set(var[t]["signals"]))
        if gone:
            sig_lost.append([t, gone])
    return {"lost": lost, "gained": gained, "tier_changed": tier_changed, "signals_lost": sig_lost}


def signal_names_lost(all_base: list[dict], all_var: list[dict]) -> dict[str, list[str]]:
    """Any signal (all tiers, weak included) present in the baseline and absent in the variant, per task."""
    b = {h["task"]: set(h["signals"]) for h in all_base}
    v = {h["task"]: set(h["signals"]) for h in all_var}
    return {t: sorted(s - v.get(t, set())) for t, s in sorted(b.items()) if s - v.get(t, set())}


def validate_verdicts(reviews: list[dict], cp10_rows: list[dict], current_ck: dict[tuple[str, str], str],
                      surviving: set[str]) -> dict:
    """Checkpoint 10 verdicts are reusable only if unique, complete, tied to the row's family and to unchanged input
    content. Duplicate keys with conflicting verdicts stay open. Returns usable false-positive keys and problems."""
    by_key: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in reviews:
        by_key[(r["id"], r["task"])].append(r)
    fam_of = {r["id"]: r["family"] for r in cp10_rows}
    cp10_ck = {(r["id"], r["split"]): r["content_key"] for r in cp10_rows}
    cp10_hits = {(r["id"], t) for r in cp10_rows if r["family"] in surviving
                 for t in blocking(r["hits"])}
    problems: list[dict] = []
    usable: set[tuple[str, str]] = set()
    for key, rs in sorted(by_key.items()):
        verdicts = {(r["verdict"], bool(r.get("uncertain"))) for r in rs}
        if len(verdicts) > 1:
            problems.append({"key": list(key), "problem": "conflicting_verdicts"})
            continue
        r = rs[0]
        if fam_of.get(key[0]) != r["family"]:
            problems.append({"key": list(key), "problem": "family_mismatch"})
            continue
        splits = [s for (i, s) in cp10_ck if i == key[0]]
        if not splits or any(current_ck.get((key[0], s)) != cp10_ck[(key[0], s)] for s in splits):
            problems.append({"key": list(key), "problem": "content_changed_or_missing"})
            continue
        if key not in cp10_hits:
            problems.append({"key": list(key), "problem": "no_matching_checkpoint10_hit"})
            continue
        if r["verdict"] == "false_positive" and not r.get("uncertain"):
            usable.add(key)
    missing = sorted(cp10_hits - set(by_key))
    for k in missing:
        problems.append({"key": list(k), "problem": "missing_verdict"})
    return {"usable_false_positive": usable, "problems": problems, "complete": not missing,
            "reviews": len(reviews), "unique_keys": len(by_key), "checkpoint10_hits": len(cp10_hits)}


# ---------------------------------------------------------------- corpus runs

def file_sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify_checkpoint10() -> None:
    man = CP10 / "sha256.txt"
    if file_sha(man) != CP10_MANIFEST_SHA256:
        raise SystemExit("checkpoint 10 manifest changed, stop")
    for line in man.read_text().splitlines():
        h, rel = line.split(maxsplit=1)
        if file_sha(ROOT / rel) != h:
            raise SystemExit(f"checkpoint 10 pin mismatch: {rel}")


def run_v3(rows: list[dict], adjudication: list[dict], preps: dict[str, dict]) -> dict:
    """Detector-only (denylist and feeds off) on every v3 row, as in the replay."""
    adj = {(a["content_key"], a["he"]): a["class"] for a in adjudication}
    derived_pairs = {k for k, c in adj.items() if c in DERIVED_CLASSES}
    derived_keys = {k[0] for k in derived_pairs}
    hits: dict[str, list[list[dict]]] = {}
    for name, (label_only, _) in VARIANTS.items():
        hits[name] = [detect_hits_variant(r["row"], preps[name], label_only=label_only) for r in rows]
    fidelity = sum(1 for r, h in zip(rows, hits["baseline"]) if scr.detect_hits(r["row"], preps["baseline"]) != h)
    if fidelity:
        raise SystemExit(f"baseline variant differs from authoritative detector on {fidelity} v3 rows")

    def summarize(hs: list[list[dict]]) -> dict:
        b = [blocking(h) for h in hs]
        pairs: dict[str, set] = defaultdict(set)  # class -> unique (content_key, task) blocking pairs
        for r, bl in zip(rows, b):
            for t in bl:
                pairs[adj.get((r["content_key"], t), "unadjudicated")].add((r["content_key"], t))
        keys_blocking = {r["content_key"] for r, bl in zip(rows, b) if bl} & derived_keys
        derived_detected = {(r["content_key"], t) for r, bl in zip(rows, b) for t in bl
                            if (r["content_key"], t) in derived_pairs}
        return {"rows_blocking": sum(1 for bl in b if bl),
                "derived_keys_blocking_any_task": len(keys_blocking),
                "derived_pairs_blocking": len(derived_detected),
                "unique_blocking_pairs_by_class": {k: len(v) for k, v in sorted(pairs.items())},
                "_derived_detected": derived_detected, "_pairs": pairs}

    out: dict[str, Any] = {"rows": len(rows), "derived_pairs": len(derived_pairs), "derived_keys": len(derived_keys),
                           "baseline_fidelity_mismatches": 0, "variants": {}}
    base = summarize(hits["baseline"])
    for name in VARIANTS:
        s = base if name == "baseline" else summarize(hits[name])
        lost_rows, gained_rows, derived_sig_lost = [], [], []
        for r, hb, hv in zip(rows, hits["baseline"], hits[name]):
            d = diff_hits(blocking(hb), blocking(hv))
            for t in d["lost"]:
                lost_rows.append({"split": r["split"], "row_index": r["row_index"], "content_key": r["content_key"],
                                  "task": t, "class": adj.get((r["content_key"], t), "unadjudicated")})
            for t in d["gained"]:
                gained_rows.append({"split": r["split"], "row_index": r["row_index"], "content_key": r["content_key"],
                                    "task": t, "class": adj.get((r["content_key"], t), "unadjudicated")})
            for t, gone in signal_names_lost(hb, hv).items():
                if (r["content_key"], t) in derived_pairs:
                    derived_sig_lost.append({"content_key": r["content_key"], "split": r["split"],
                                             "row_index": r["row_index"], "task": t, "signals": gone})
        lost_pairs = Counter(x["class"] for x in {(x["content_key"], x["task"]): x for x in lost_rows}.values())
        gained_pairs = Counter(x["class"] for x in {(x["content_key"], x["task"]): x for x in gained_rows}.values())
        out["variants"][name] = {
            **{k: v for k, v in s.items() if not k.startswith("_")},
            "derived_pairs_lost": sorted(map(list, base["_derived_detected"] - s["_derived_detected"])),
            "derived_signals_lost_any_tier": derived_sig_lost,
            "lost_blocking_row_hits": len(lost_rows), "gained_blocking_row_hits": len(gained_rows),
            "lost_unique_pairs_by_class": dict(sorted(lost_pairs.items())),
            "gained_unique_pairs_by_class": dict(sorted(gained_pairs.items())),
            "lost_row_hits": lost_rows, "gained_row_hits": gained_rows,
        }
    return out


def run_round4(sft_rows: list[dict], rl_rows: list[dict], preps: dict[str, dict], cp10: dict,
               reviews: list[dict]) -> dict:
    from data_gen.round4_v3_exposure_audit import normalize_export_row
    recs = []
    for split, rs in (("sft", sft_rows), ("rl", rl_rows)):
        for i, row in enumerate(rs):
            ck = normalize_export_row(row, split="sft_train" if split == "sft" else "rl_problems",
                                      row_index=i)["content_key"]
            recs.append({"id": row["id"], "split": split, "family": row["family_id"], "content_key": ck,
                         "rec": scr.r4_content(row)})
    cp10_rows = {(r["id"], r["split"]): r for r in cp10["rows"]}
    if {(r["id"], r["split"]) for r in recs} != set(cp10_rows):
        raise SystemExit("Round 4 rows differ from checkpoint 10, stop")
    surviving = {f for f, v in cp10["families"].items() if scr.PRIOR_ORDER[v["prior_effective"]] < 2}
    hits = {name: [detect_hits_variant(r["rec"], preps[name], label_only=lo) for r in recs]
            for name, (lo, _) in VARIANTS.items()}
    fidelity = sum(1 for r, h in zip(recs, hits["baseline"]) if scr.detect_hits(r["rec"], preps["baseline"]) != h)
    cp10_mismatch = sum(1 for r, h in zip(recs, hits["baseline"]) if cp10_rows[(r["id"], r["split"])]["hits"] != h)
    if fidelity or cp10_mismatch:
        raise SystemExit(f"baseline mismatch on Round 4: detector {fidelity}, checkpoint 10 {cp10_mismatch}")
    vv = validate_verdicts(reviews, cp10["rows"], {(r["id"], r["split"]): r["content_key"] for r in recs}, surviving)
    usable = vv.pop("usable_false_positive")
    out: dict[str, Any] = {"rows": len(recs), "surviving_families": len(surviving), "verdicts": vv,
                           "baseline_fidelity_mismatches": 0, "baseline_checkpoint10_mismatches": 0, "variants": {}}
    for name in VARIANTS:
        surv_pairs: set[tuple[str, str]] = set()
        fams_hit: set[str] = set()
        lost, gained, tier_changed = [], [], []
        rows_blocking = 0
        for r, hb, hv in zip(recs, hits["baseline"], hits[name]):
            bv = blocking(hv)
            rows_blocking += bool(bv)
            if r["family"] in surviving:
                surv_pairs |= {(r["id"], t) for t in bv}
                if bv:
                    fams_hit.add(r["family"])
            d = diff_hits(blocking(hb), bv)
            base_entry = {"id": r["id"], "split": r["split"], "family": r["family"],
                          "surviving": r["family"] in surviving}
            lost += [{**base_entry, "task": t} for t in d["lost"]]
            gained += [{**base_entry, "task": t} for t in d["gained"]]
            tier_changed += [{**base_entry, "task": t, "from": a, "to": b} for t, a, b in d["tier_changed"]]
        open_pairs = sorted(p for p in surv_pairs if p not in usable)
        open_fams = sorted({r["family"] for r in recs if r["family"] in surviving
                            for p in open_pairs if p[0] == r["id"]})
        lost_surv = {(x["id"], x["task"]) for x in lost if x["surviving"]}
        out["variants"][name] = {
            "rows_blocking": rows_blocking,
            "surviving_unique_pairs": len(surv_pairs), "surviving_families_hit": len(fams_hit),
            "surviving_pairs_without_usable_verdict": [list(p) for p in open_pairs],
            "families_open_after_verdict_reuse": open_fams,
            "lost_surviving_pairs": len(lost_surv),
            "lost_surviving_pairs_with_fp_verdict": len(lost_surv & usable),
            "lost_row_hits": lost, "gained_row_hits": gained, "tier_changed": tier_changed,
        }
    return out


def main() -> None:
    from data_gen.round4_training_decision import validate_training_supply_decision
    verify_checkpoint10()
    adj = scr.load_adjudication()
    rows, miss = scr.load_rows()
    if miss:
        raise SystemExit(f"missing inputs, no clearance: {miss}")
    texts = list({r["content_key"]: record_text(r["row"]) for r in rows}.values())
    preps, calib = {}, {}
    for name, (_, af) in VARIANTS.items():
        preps[name], calib[name] = build_prep(texts, array_filter=af)
    dropped_lits = sorted({lit for t0 in scr.prepare_tasks(scr.load_eval_tasks()[0])["tasks"] for lit in t0["lits"]
                           if is_simple_int_array(lit)})
    replay_cp10 = json.loads((CP10 / "replay.json").read_text())["detector_only"]
    print("v3 corpus…", file=sys.stderr)
    v3 = run_v3(rows, adj, preps)
    b = v3["variants"]["baseline"]
    if (b["rows_blocking"], b["derived_keys_blocking_any_task"]) != (
            replay_cp10["rows_blocking_tier_total"], replay_cp10["keys_blocking_tier_hit"]):
        raise SystemExit("baseline v3 counts differ from checkpoint 10 replay, stop")
    print("Round 4 corpus…", file=sys.stderr)
    prev = validate_training_supply_decision(check_overlaps=False)
    cp10 = json.loads((CP10 / "round4_screen.json").read_text())
    reviews = json.loads((CP10 / "round4_screen_review.json").read_text())["reviews"]
    r4 = run_round4(prev["all_sft_rows"], prev["all_rl_rows"], preps, cp10, reviews)
    rep = {
        "clearance_granted": False, "adopted": False, "authoritative": "checkpoint10 round4_overlap_screen",
        "variants": {k: {"label_only": a, "array_filter": b2} for k, (a, b2) in VARIANTS.items()},
        "calibration": calib, "simple_array_task_literals": dropped_lits,
        "inputs": {"checkpoint10_manifest_sha256": CP10_MANIFEST_SHA256,
                   "training_supply_decision_sha256": prev["training_supply_decision_sha256"],
                   "adjudication_sha256": file_sha(scr.ADJ_PATH),
                   "overlap_screen_sha256": file_sha(Path(scr.__file__))},
        "v3": v3, "round4": r4,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "comparison.json").write_text(json.dumps(rep, indent=1, sort_keys=True, default=sorted) + "\n")
    summary = {
        "calibration": calib,
        "v3": {k: {kk: vv for kk, vv in v.items() if not kk.endswith("row_hits") and kk != "derived_signals_lost_any_tier"}
               | {"derived_signals_lost_any_tier": len(v["derived_signals_lost_any_tier"])}
               for k, v in v3["variants"].items()},
        "round4": {"verdicts": r4["verdicts"] | {"problems": len(r4["verdicts"]["problems"])},
                   **{k: {kk: (len(vv) if isinstance(vv, list) else vv) for kk, vv in v.items()}
                      for k, v in r4["variants"].items()}},
    }
    print(json.dumps(summary, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
