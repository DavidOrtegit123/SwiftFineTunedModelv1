"""Round 4 §2 versioned next-corpus screen, detector v2 (offline, $0). Never grants clearance.

Astra 6.3 Medium (2026-12-13) adopted only the checkpoint 12 `array_filter` change for the *next* corpus. This
module integrates exactly that change and nothing else:

* the simple-integer-array predicate and filter are imported unchanged from `round4_detector_variants`
  (pinned by the checkpoint 12 manifest), and run before the unchanged literal calibration;
* signature logic (`S_sig`, `S_ext` including extended names and type-versus-label matches), tiers, thresholds,
  the denylist, feeds and translation gate all come unchanged from `round4_overlap_screen`.

The historical path stays authoritative for the current snapshot: `round4_overlap_screen` and the checkpoint 10
and 12 evidence are read only and verified by hash before every run. Verdicts are reusable only under strict rules:
missing, conflicting, uncertain, non-false-positive, family-mismatched or content-changed verdicts leave the hit
open, and an open hit keeps its family at `needs_review`.

    uv run python -m data_gen.round4_detector_v2 parity   # writes checkpoint13_detector_v2/
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from data_gen import round4_detector_variants as V
from data_gen import round4_overlap_screen as scr

ROOT = scr.ROOT
DETECTOR_VERSION = "r4s2-detector-v2"
DETECTOR_CHANGE = "checkpoint12 array_filter (simple integer-array literals dropped before calibration)"
HISTORICAL_VERSION = "r4s2-detector-v1 (checkpoint 10 round4_overlap_screen, authoritative for the current snapshot)"

CP10_MANIFEST_SHA256 = V.CP10_MANIFEST_SHA256
CP12 = ROOT / "data/synth/round4/checkpoint12_detector_variants"
CP12_MANIFEST_SHA256 = "9d2ea52b4ca3a868aa30d118b0f44d10cccbd0c30d444bf14ccc1beb26f04884"
# Checkpoint 12 bundled unrelated regression-test fixes (e.g. DeepSeek mock fixtures in tests/test_round4_s2.py,
# legitimately updated again in 0b76176) alongside the detector-variant artifacts. Pin the immutable checkpoint 12
# manifest itself plus every detector code/test/evidence artifact it records, without freezing unrelated test files.
CP12_DETECTOR_PINS = (
    "data_gen/round4_detector_variants.py",
    "tests/test_round4_detector_variants.py",
    "data/synth/round4/checkpoint12_detector_variants/comparison.json",
    "data/synth/round4/checkpoint12_detector_variants/run.log",
)
OVERLAP_SCREEN_SHA256 = "248b6fa8b781c662b4e6e84e8618b33adbfcc2274b64e74bc2ce783775d58411"
OUT_DIR = ROOT / "data/synth/round4/checkpoint13_detector_v2"
SPEC_PATH = OUT_DIR / "detector_spec.json"
HE27 = ("1a26498c", "HumanEval_27_flip_case")  # partial uncertain derivative caught only through S_ext

blocking = V.blocking
is_simple_int_array = V.is_simple_int_array


# ---------------------------------------------------------------- pins

def file_sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify_pins() -> dict[str, str]:
    """Stop unless checkpoint 10, checkpoint 12 detector/evidence artifacts and the screen are unchanged."""
    V.verify_checkpoint10()
    man = CP12 / "sha256.txt"
    if not man.is_file() or file_sha(man) != CP12_MANIFEST_SHA256:
        raise SystemExit("checkpoint 12 manifest missing or changed, stop")
    entries = dict(line.split(maxsplit=1)[::-1] for line in man.read_text().splitlines() if line.strip())
    for rel in CP12_DETECTOR_PINS:
        h = entries.get(rel)
        if not h or file_sha(ROOT / rel) != h:
            raise SystemExit(f"checkpoint 12 pin mismatch: {rel}")
    if file_sha(Path(scr.__file__)) != OVERLAP_SCREEN_SHA256:
        raise SystemExit("round4_overlap_screen.py changed, stop")
    return {"checkpoint10_manifest_sha256": CP10_MANIFEST_SHA256, "checkpoint12_manifest_sha256": CP12_MANIFEST_SHA256,
            "checkpoint12_detector_pins_verified": sorted(CP12_DETECTOR_PINS),
            "overlap_screen_sha256": OVERLAP_SCREEN_SHA256,
            "detector_variants_sha256": file_sha(Path(V.__file__))}


# ---------------------------------------------------------------- detector v2

def build_prep(calibration_texts: Iterable[str], eval_files: dict[str, Path] | None = None) -> tuple[dict, dict]:
    """Evaluation tasks, then the checkpoint 12 array filter, then the unchanged preparation and calibration."""
    tasks, missing = scr.load_eval_tasks(eval_files)
    if missing:
        raise SystemExit(f"missing inputs, no clearance: {missing}")
    dropped = V.filter_simple_arrays(tasks)
    prep = scr.prepare_tasks(tasks)
    common = scr.calibrate_literals(prep, calibration_texts)
    return prep, {"simple_array_literals_dropped": dropped, "common_literals_dropped": common,
                  "max_literal_rows": scr.MAX_LITERAL_ROWS,
                  "task_literals_after_calibration": sum(len(t["lits"]) for t in prep["tasks"])}


def detector_spec(prep: dict, calib: dict) -> dict:
    """Canonical description of everything the detector matches against. Its hash freezes the detector."""
    tasks = [{"task": t["task"], "bench": t["bench"], "entry_canon": t["entry_canon"], "params": list(t["params"]),
              "lits": sorted(t["lits"]), "doc5": sorted(" ".join(g) for g in t["doc5"]),
              "body_norm_sha256": scr.sha(t["body_norm"])} for t in prep["tasks"]]
    thresholds = {k: getattr(scr, k) for k in ("SIM_THRESHOLD", "SIM_BLOCK", "SIM_TOP", "MIN_EXT_LEN",
                                                "MIN_DOC_BLOCK", "MIN_SIM_TOKENS", "MAX_LITERAL_ROWS", "MAX_LIT_TASKS")}
    body = {"version": DETECTOR_VERSION, "change": DETECTOR_CHANGE, "thresholds": thresholds,
            "common_names": sorted(scr.COMMON), "calibration": calib,
            "idf_sha256": scr.sha(json.dumps(prep["idf"], sort_keys=True)), "tasks": tasks}
    return {**body, "spec_sha256": scr.sha(json.dumps(body, sort_keys=True))}


def detect(record: dict, prep: dict) -> list[dict]:
    """The unchanged authoritative detector, run on the v2 (array-filtered) preparation."""
    return scr.detect_hits(record, prep)


def v3_calibration_texts() -> tuple[list[dict], list[str]]:
    rows, miss = scr.load_rows()
    if miss:
        raise SystemExit(f"missing inputs, no clearance: {miss}")
    return rows, list({r["content_key"]: scr.record_text(r["row"]) for r in rows}.values())


def load_frozen_prep(spec_path: Path = SPEC_PATH) -> tuple[dict, dict]:
    """Rebuild the v2 preparation from the frozen v3 calibration corpus and stop unless it equals the recorded spec.
    A next corpus is screened with this preparation: no recalibration or retuning on new data."""
    if not spec_path.is_file():
        raise SystemExit(f"missing inputs, no clearance: {spec_path}")
    recorded = json.loads(spec_path.read_text())
    _, texts = v3_calibration_texts()
    prep, calib = build_prep(texts)
    spec = detector_spec(prep, calib)
    if spec["spec_sha256"] != recorded["spec_sha256"] or spec["version"] != recorded["version"]:
        raise SystemExit("detector v2 spec differs from the recorded spec, stop")
    return prep, spec


# ---------------------------------------------------------------- strict verdict reuse

def resolve_verdicts(verdicts: list[dict], basis_rows: list[dict], current_rows: list[dict],
                     surviving: set[str]) -> dict:
    """Decide which current blocking (id, task) hits are resolved as false positives.

    `basis_rows` are the screened rows the reviewer saw ({id, split, family, content_key, hits}); `current_rows` are
    the rows screened now, in the same shape. A current hit is resolved only by exactly one consistent, certain
    false-positive verdict that names the row's current family, whose reviewed hit exists in the basis, and whose
    row content is unchanged on every split. Everything else stays open. Never clears anything.
    """
    by_key: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for v in verdicts:
        by_key[(v["id"], v["task"])].append(v)
    basis_ck = {(r["id"], r["split"]): r["content_key"] for r in basis_rows}
    cur_ck = {(r["id"], r["split"]): r["content_key"] for r in current_rows}
    cur_fam = {r["id"]: r["family"] for r in current_rows}
    basis_hits = {(r["id"], t) for r in basis_rows for t in blocking(r["hits"])}
    current = {(r["id"], t) for r in current_rows if r["family"] in surviving for t in blocking(r["hits"])}
    problems: list[dict] = []
    usable: set[tuple[str, str]] = set()
    for key, vs in sorted(by_key.items()):
        kinds = {(v["verdict"], bool(v.get("uncertain"))) for v in vs}
        if len(kinds) > 1:
            problems.append({"key": list(key), "problem": "conflicting_verdicts"})
            continue
        v = vs[0]
        if cur_fam.get(key[0]) != v["family"]:
            problems.append({"key": list(key), "problem": "family_mismatch"})
            continue
        splits = sorted({s for (i, s) in basis_ck if i == key[0]} | {s for (i, s) in cur_ck if i == key[0]})
        if not splits or any(basis_ck.get((key[0], s)) is None or basis_ck.get((key[0], s)) != cur_ck.get((key[0], s))
                             for s in splits):
            problems.append({"key": list(key), "problem": "content_changed_or_missing"})
            continue
        if key not in basis_hits:
            problems.append({"key": list(key), "problem": "no_matching_reviewed_hit"})
            continue
        if v["verdict"] == "false_positive" and not v.get("uncertain"):
            usable.add(key)
    resolved = current & usable
    open_pairs = sorted(current - usable)
    for k in sorted(current - set(by_key)):
        problems.append({"key": list(k), "problem": "missing_verdict"})
    return {"resolved": sorted(map(list, resolved)), "open": [list(k) for k in open_pairs],
            "verdicts_without_current_hit": sorted(map(list, usable - current)), "problems": problems,
            "complete": not (current - set(by_key)), "verdicts": len(verdicts), "unique_keys": len(by_key),
            "current_blocking_pairs": len(current)}


def apply_strict_resolution(rep: dict, resolution: dict) -> dict:
    """Family-level outcome after strict verdict reuse. Only detector-only restrictions whose every blocking hit is
    resolved return to the prior status. Denylist, feed and translation restrictions and prior blocks never change."""
    resolved = {tuple(k) for k in resolution["resolved"]}
    by_fam = defaultdict(list)
    for r in rep["rows"]:
        by_fam[r["family"]].append(r)
    open_fams = []
    for fam, v in rep["families"].items():
        v["after_review"] = v["final"]
        if v["screen_restriction"] == "none" or scr.PRIOR_ORDER[v["prior_effective"]] >= 2:
            continue
        hits = [(r["id"], t) for r in by_fam[fam] for x in r["reasons"] if x["layer"] == "detector" for t in x["tasks"]]
        other = [x for r in by_fam[fam] for x in r["reasons"] if x["layer"] != "detector"]
        v["screen_resolved"] = bool(hits) and not other and all(h in resolved for h in hits)
        if v["screen_resolved"]:
            v["after_review"] = v["prior_effective"]
        else:
            open_fams.append(fam)
    rep["summary"]["after_review"] = dict(Counter(v["after_review"] for v in rep["families"].values()))
    rep["summary"]["open_review_families"] = sorted(open_fams)
    rep["clearance_granted"] = False
    return rep


def screen_round4_v2(sft_rows: list[dict], rl_rows: list[dict], family_status: dict[str, str],
                     newly_affected: set[str], deny: dict, prep: dict, spec: dict, verdicts: list[dict],
                     basis_rows: list[dict]) -> dict:
    """Versioned screen of a Round 4-format corpus: unchanged layers, v2 detector, strict verdict reuse."""
    rep = scr.screen_round4(sft_rows, rl_rows, family_status, newly_affected, deny, prep)
    surviving = {f for f, v in rep["families"].items() if scr.PRIOR_ORDER[v["prior_effective"]] < 2}
    rep["verdict_resolution"] = resolve_verdicts(verdicts, basis_rows, rep["rows"], surviving)
    apply_strict_resolution(rep, rep["verdict_resolution"])
    rep["detector"] = {"version": DETECTOR_VERSION, "spec_sha256": spec["spec_sha256"]}
    return rep


# ---------------------------------------------------------------- parity on the two saved corpora

def _row_diff(base: list[dict], new: list[dict]) -> dict[str, list]:
    return V.diff_hits(blocking(base), blocking(new))


def derived_lost(base_detected: set, new_detected: set) -> set:
    """Derived pairs the historical detector blocks and v2 does not. Pairs neither blocks are not losses."""
    return base_detected - new_detected


def parity_v3(rows: list[dict], adj: list[dict], prep_base: dict, prep_v2: dict, prep_cp12: dict,
              cp12_v3: dict) -> dict:
    """Detector-only on every v3 row: exact hit equality with the checkpoint 12 variant, the recorded lost and gained
    lists, the recorded counts, every derived pair and signal, and the HE27 detection."""
    adj_cls = {(a["content_key"], a["he"]): a["class"] for a in adj}
    derived = {k for k, c in adj_cls.items() if c in V.DERIVED_CLASSES}
    mism_cp12, lost, gained, tier_changed, derived_sig_lost = 0, [], [], [], []
    pairs: dict[str, set] = defaultdict(set)
    derived_detected, derived_base, rows_blocking, he27 = set(), set(), 0, []
    for r in rows:
        h2 = detect(r["row"], prep_v2)
        if h2 != V.detect_hits_variant(r["row"], prep_cp12, label_only=False):
            mism_cp12 += 1
        hb = scr.detect_hits(r["row"], prep_base)
        derived_base |= {(r["content_key"], t) for t in blocking(hb) if (r["content_key"], t) in derived}
        d = _row_diff(hb, h2)
        ent = {"split": r["split"], "row_index": r["row_index"], "content_key": r["content_key"]}
        lost += [{**ent, "task": t, "class": adj_cls.get((r["content_key"], t), "unadjudicated")} for t in d["lost"]]
        gained += [{**ent, "task": t, "class": adj_cls.get((r["content_key"], t), "unadjudicated")} for t in d["gained"]]
        tier_changed += [{**ent, "task": t, "from": a, "to": b} for t, a, b in d["tier_changed"]]
        for t, gone in V.signal_names_lost(hb, h2).items():
            if (r["content_key"], t) in derived:
                derived_sig_lost.append({**ent, "task": t, "signals": gone})
        b2 = blocking(h2)
        rows_blocking += bool(b2)
        for t in b2:
            pairs[adj_cls.get((r["content_key"], t), "unadjudicated")].add((r["content_key"], t))
            if (r["content_key"], t) in derived:
                derived_detected.add((r["content_key"], t))
        if r["content_key"].startswith(HE27[0]):
            sig = next((h["signals"] for h in h2 if h["task"] == HE27[1]), {})
            he27.append({**ent, "signals": sorted(sig), "S_ext": sig.get("S_ext"),
                         "tier": scr.hit_tiers(sig) if sig else "miss"})
    rec = {"rows_blocking": rows_blocking, "derived_pairs_blocking": len(derived_detected),
           "unique_blocking_pairs_by_class": {k: len(v) for k, v in sorted(pairs.items())},
           "lost_row_hits": lost, "gained_row_hits": gained}
    checks = {k: rec[k] == cp12_v3[k] for k in rec}
    return {"rows": len(rows), "hit_mismatches_vs_checkpoint12_variant": mism_cp12,
            "matches_checkpoint12_record": checks, **{k: v for k, v in rec.items() if not k.endswith("row_hits")},
            "lost_row_hits": len(lost), "gained_row_hits": len(gained), "tier_changed_row_hits": tier_changed,
            "derived_pairs": len(derived), "derived_pairs_blocking_baseline": len(derived_base),
            "derived_pairs_lost": sorted(map(list, derived_lost(derived_base, derived_detected))),
            "derived_signals_lost_any_tier": derived_sig_lost, "he27": he27}


def parity_round4(prev: dict, prep_v2: dict, prep_cp12: dict, spec: dict, cp10: dict, cp12_r4: dict,
                  cp10_reviews: list[dict]) -> dict:
    """Versioned Round 4 screen against the stored checkpoint 10 hits, the checkpoint 12 lost list and the stored
    checkpoint 10 family outcomes, with strict reuse of the 32 checkpoint 10 verdicts."""
    adj = scr.load_adjudication()
    status, newly = scr.load_round4_status()
    deny = scr.build_denylist(adj, scr.load_reviews())
    rep = screen_round4_v2(prev["all_sft_rows"], prev["all_rl_rows"], status, newly, deny, prep_v2, spec,
                           cp10_reviews, cp10["rows"])
    cp10_rows = {(r["id"], r["split"]): r for r in cp10["rows"]}
    if {(r["id"], r["split"]) for r in rep["rows"]} != set(cp10_rows):
        raise SystemExit("Round 4 rows differ from checkpoint 10, stop")
    src = {(x["id"], split): x for split, xs in (("sft", prev["all_sft_rows"]), ("rl", prev["all_rl_rows"]))
           for x in xs}
    mism_cp12, ck_changed, lost, gained, tier_changed = 0, 0, [], [], []
    for r in rep["rows"]:
        key = (r["id"], r["split"])
        if r["hits"] != V.detect_hits_variant(scr.r4_content(src[key]), prep_cp12, label_only=False):
            mism_cp12 += 1
        ck_changed += r["content_key"] != cp10_rows[key]["content_key"]
        d = _row_diff(cp10_rows[key]["hits"], r["hits"])
        ent = {"family": r["family"], "id": r["id"], "split": r["split"]}
        lost += [{**ent, "task": t} for t in d["lost"]]
        gained += [{**ent, "task": t} for t in d["gained"]]
        tier_changed += [{**ent, "task": t, "from": a, "to": b} for t, a, b in d["tier_changed"]]
    surviving = {f for f, v in rep["families"].items() if scr.PRIOR_ORDER[v["prior_effective"]] < 2}
    cp12_lost = sorted((x["id"], x["split"], x["task"]) for x in cp12_r4["lost_row_hits"])
    fam_changes = sorted(f for f, v in rep["families"].items()
                         if v["after_review"] != cp10["families"][f]["after_review"])
    tracks = Counter((v["track"], v["after_review"]) for v in rep["families"].values()
                     if v["after_review"] in ("kept", "quarantined"))
    rows_blocking = sum(1 for r in rep["rows"] if blocking(r["hits"]))
    return {
        "rows": len(rep["rows"]), "surviving_families": len(surviving),
        "hit_mismatches_vs_checkpoint12_variant": mism_cp12, "content_keys_changed_vs_checkpoint10": ck_changed,
        "rows_blocking": rows_blocking, "rows_blocking_checkpoint12": cp12_r4["rows_blocking"],
        "lost_vs_checkpoint10": len(lost), "gained_vs_checkpoint10": len(gained), "tier_changed": tier_changed,
        "lost_equals_checkpoint12": sorted((x["id"], x["split"], x["task"]) for x in lost) == cp12_lost,
        "verdict_resolution": {k: (len(v) if k in ("resolved", "open") else v)
                               for k, v in rep["verdict_resolution"].items()},
        "families_changed_vs_checkpoint10": fam_changes,
        "open_review_families": rep["summary"]["open_review_families"],
        "after_review": rep["summary"]["after_review"],
        "tracks": {f"{t}/{s}": n for (t, s), n in sorted(tracks.items())},
        "detector": rep["detector"], "clearance_granted": rep["clearance_granted"],
    }


def run_parity() -> dict:
    from data_gen.round4_training_decision import validate_training_supply_decision
    pins = verify_pins()
    cp12 = json.loads((CP12 / "comparison.json").read_text())
    rows, texts = v3_calibration_texts()
    tasks0, _ = scr.load_eval_tasks()
    prep_base = scr.prepare_tasks(tasks0)
    scr.calibrate_literals(prep_base, texts)
    prep_v2, calib = build_prep(texts)
    prep_cp12, calib_cp12 = V.build_prep(texts, array_filter=True)
    spec, spec_cp12 = detector_spec(prep_v2, calib), detector_spec(prep_cp12, calib_cp12)
    if calib != cp12["calibration"]["array_filter"] or spec["spec_sha256"] != spec_cp12["spec_sha256"]:
        raise SystemExit("v2 preparation differs from the checkpoint 12 array_filter preparation, stop")
    dropped = sorted({lit for t in scr.prepare_tasks(scr.load_eval_tasks()[0])["tasks"] for lit in t["lits"]
                      if is_simple_int_array(lit)})
    if dropped != cp12["simple_array_task_literals"]:
        raise SystemExit("simple-array literal set differs from checkpoint 12, stop")
    print("v3 corpus…", file=sys.stderr)
    adj = scr.load_adjudication()
    v3 = parity_v3(rows, adj, prep_base, prep_v2, prep_cp12, cp12["v3"]["variants"]["array_filter"])
    replay = scr.replay(rows, adj, prep_v2, scr.load_reviews())
    print("Round 4 corpus…", file=sys.stderr)
    prev = validate_training_supply_decision(check_overlaps=False)
    cp10 = json.loads((V.CP10 / "round4_screen.json").read_text())
    reviews = json.loads((V.CP10 / "round4_screen_review.json").read_text())["reviews"]
    r4 = parity_round4(prev, prep_v2, prep_cp12, spec, cp10, cp12["round4"]["variants"]["array_filter"], reviews)
    return {
        "version": DETECTOR_VERSION, "change": DETECTOR_CHANGE, "historical": HISTORICAL_VERSION,
        "clearance_granted": False, "spec_sha256": spec["spec_sha256"], "calibration": calib,
        "simple_array_task_literals": dropped, "pins": pins,
        "inputs": {"adjudication_sha256": file_sha(scr.ADJ_PATH),
                   "training_supply_decision_sha256": prev["training_supply_decision_sha256"],
                   "checkpoint12_comparison_sha256": file_sha(CP12 / "comparison.json")},
        "v3": v3,
        "v3_replay": {"detector_only": {k: replay["detector_only"][k] for k in (
            "keys_with_any_hit", "keys_blocking_tier_hit", "rows_blocking_tier_total", "recall_blocking_tier",
            "keys_with_hit_on_adjudicated_task", "tier_of_adjudicated_hit")},
            "combined": replay["combined"], "derived_keys": replay["derived_keys"]},
        "round4": r4,
    }, spec


def acceptance(rep: dict) -> list[str]:
    """Every parity criterion; an empty list means v2 matches checkpoint 12 exactly."""
    v3, r4, fails = rep["v3"], rep["round4"], []
    if v3["hit_mismatches_vs_checkpoint12_variant"] or r4["hit_mismatches_vs_checkpoint12_variant"]:
        fails.append("hits differ from the checkpoint 12 array_filter variant")
    if not all(v3["matches_checkpoint12_record"].values()):
        fails.append(f"v3 record mismatch {v3['matches_checkpoint12_record']}")
    if (v3["derived_pairs_lost"] or v3["derived_signals_lost_any_tier"]
            or v3["derived_pairs_blocking"] != v3["derived_pairs_blocking_baseline"]):
        fails.append("derived pair or signal lost")
    if not v3["he27"] or any(h["tier"] != "strong" or not h["S_ext"] for h in v3["he27"]):
        fails.append("HE27 S_ext detection lost")
    if rep["v3_replay"]["combined"]["escapes"]:
        fails.append("combined escapes")
    if r4["rows_blocking"] != r4["rows_blocking_checkpoint12"] or not r4["lost_equals_checkpoint12"]:
        fails.append("Round 4 lost hits differ from checkpoint 12")
    if r4["gained_vs_checkpoint10"] or r4["tier_changed"] or r4["content_keys_changed_vs_checkpoint10"]:
        fails.append("Round 4 gained hits, tier changes or content changes")
    if r4["verdict_resolution"]["problems"] or r4["open_review_families"] or r4["families_changed_vs_checkpoint10"]:
        fails.append("Round 4 verdict problems, open families or family changes")
    if r4["clearance_granted"] or rep["clearance_granted"]:
        fails.append("clearance flag set")
    return fails


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["parity"])
    ap.parse_args()
    rep, spec = run_parity()
    rep["acceptance_failures"] = acceptance(rep)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SPEC_PATH.write_text(json.dumps(spec, indent=1, sort_keys=True) + "\n")
    (OUT_DIR / "parity.json").write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n")
    summary = {k: v for k, v in rep.items() if k not in ("simple_array_task_literals",)}
    summary["v3"] = {k: v for k, v in rep["v3"].items() if k != "tier_changed_row_hits"} | {
        "tier_changed_row_hits": len(rep["v3"]["tier_changed_row_hits"])}
    print(json.dumps(summary, indent=1, sort_keys=True))
    if rep["acceptance_failures"]:
        raise SystemExit(f"parity failed: {rep['acceptance_failures']}")


if __name__ == "__main__":
    main()
