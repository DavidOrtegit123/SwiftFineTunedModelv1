"""Read-only v3 HumanEval contamination aggregation and pass@1 sensitivity (Round 4, checkpoint 9).

Implements CRITERIA.md §5-§6 and CRITERIA_ADDENDUM_1.md in
`data/synth/round4/checkpoint9_v3_he_contamination/`. Inputs are the candidate files, the recorded
per-pair verdicts and existing `results/*.json` `per_problem_passed` maps. Nothing is generated,
executed, scored or sent anywhere.

    python -m data_gen.round4_v3_he_contamination aggregate
    python -m data_gen.round4_v3_he_contamination sensitivity
"""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVID = ROOT / "data/synth/round4/checkpoint9_v3_he_contamination"
EXPORTS = ROOT / "data/synth/round3/swift_data_v3"
HE_PATH = ROOT / "data/eval/humaneval_swift.jsonl"
RESULTS = ROOT / "results"
SPLITS = ("sft_train", "sft_val", "rl_problems")
TRAINING = ("sft_train", "rl_problems")
SEVERITY = {"false_positive": 0, "generic": 1, "partial": 2, "substantive": 3}
V3_MODELS = {
    "swiftcoder-0.5b-mlx-4bit": "0.5B (MLX 4-bit proxy)",
    "swiftcoder-0.5b-mlx-8bit": "0.5B (MLX 8-bit proxy)",
    "swiftcoder-1.5b-sft": "1.5B SFT", "swiftcoder-1.5b-grpo": "1.5B GRPO",
    "swiftcoder-1.5b-soup-a20": "1.5B soup a20", "swiftcoder-1.5b-soup-a30": "1.5B soup a30 (published)",
    "swiftcoder-1.5b-soup-a35": "1.5B soup a35", "swiftcoder-1.5b-soup-a50": "1.5B soup a50",
    "swiftcoder-3b-sft": "3B SFT", "swiftcoder-3b-grpo": "3B GRPO",
    "swiftcoder-3b-soup-a20": "3B soup a20", "swiftcoder-3b-soup-a30": "3B soup a30",
    "swiftcoder-3b-soup-a35": "3B soup a35", "swiftcoder-3b-soup-a50": "3B soup a50",
}
REFERENCES = {
    "qwen2.5-coder-3b-ref": "Qwen2.5-Coder-3B (3B base)", "qwen2.5-coder-7b-ref": "Qwen2.5-Coder-7B",
    "qwen3-4b-nothink-ref": "Qwen3-4B", "codellama-7b-ref": "CodeLlama-7B",
}
SAME_FAMILY_BASE = {m: "qwen2.5-coder-3b-ref" for m in V3_MODELS if m.startswith("swiftcoder-3b")}
N_PERM = 20_000
SEED = 0


# ---------------------------------------------------------------- verdicts and aggregation

def _verdict(cls: str, eq: str, unc: str, note: str) -> dict:
    if cls not in SEVERITY:
        raise ValueError(f"unknown class {cls!r}")
    if eq not in ("", "0", "1") or unc not in ("", "1"):
        raise ValueError(f"bad flags eq={eq!r} uncertain={unc!r}")
    if eq and cls != "generic":
        raise ValueError("equivalent is recorded only for generic verdicts")
    return {"class": cls, "equivalent": eq == "1", "uncertain": unc == "1", "note": note}


def parse_verdicts(lines) -> dict[int, dict]:
    """`k|class|equivalent|uncertain|note` lines -> {k: verdict}; identical repeats allowed."""
    out: dict[int, dict] = {}
    for line in lines:
        line = line.rstrip("\n")
        if not line.strip():
            continue
        k, cls, eq, unc, note = line.split("|", 4)
        v = _verdict(cls, eq, unc, note)
        k = int(k)
        if k in out and out[k] != v:
            raise ValueError(f"conflicting verdicts for candidate {k}")
        out[k] = v
    return out


def build_adjudication(candidates: list[dict], verdicts: dict[int, dict], origin: str) -> list[dict]:
    if set(verdicts) != set(range(len(candidates))):
        missing = sorted(set(range(len(candidates))) - set(verdicts))
        extra = sorted(set(verdicts) - set(range(len(candidates))))
        raise ValueError(f"{origin}: verdict coverage mismatch, missing={missing[:10]} extra={extra[:10]}")
    return [{**c, **verdicts[i], "origin": origin, "index": i} for i, c in enumerate(candidates)]


def _he_num(name: str) -> int:
    return int(name.split("_")[1])


def exposure_lists(records: list[dict]) -> dict[str, dict[str, list[str]]]:
    """Per scope (each split and the training union): strict, broad, functional, strict_certain lists."""
    scopes = {**{s: (s,) for s in SPLITS}, "training": TRAINING}
    out = {}
    for scope, splits in scopes.items():
        level: dict[str, int] = defaultdict(int)
        certain_strict, functional = set(), set()
        for r in records:
            if r["split"] not in splits:
                continue
            sev = SEVERITY[r["class"]]
            level[r["he"]] = max(level[r["he"]], sev)
            if sev == 3 and not r["uncertain"]:
                certain_strict.add(r["he"])
            if sev >= 2 or (r["class"] == "generic" and r["equivalent"]):
                functional.add(r["he"])
        out[scope] = {
            "strict": sorted((t for t, v in level.items() if v == 3), key=_he_num),
            "broad": sorted((t for t, v in level.items() if v >= 2), key=_he_num),
            "functional": sorted(functional, key=_he_num),
            "strict_certain": sorted(certain_strict, key=_he_num),
        }
    return out


# ---------------------------------------------------------------- sensitivity math

def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def subset_pass(pp: dict, tasks) -> tuple[int, int, float, float, float]:
    tasks = list(tasks)
    k = sum(1 for t in tasks if pp[t])
    n = len(tasks)
    lo, hi = wilson(k, n)
    return (k, n, (k / n) if n else 0.0, lo, hi)


def _gain_gap(gain: dict, exposed: set, tasks: list) -> float:
    e = [gain[t] for t in tasks if t in exposed]
    u = [gain[t] for t in tasks if t not in exposed]
    if not e or not u:
        return 0.0
    return sum(e) / len(e) - sum(u) / len(u)


def diff_in_diff(model_pp: dict, base_pp: dict, exposed, tasks) -> float:
    """Mean per-task gain (model - base) on exposed tasks minus the same on unexposed tasks."""
    gain = {t: int(bool(model_pp[t])) - int(bool(base_pp[t])) for t in tasks}
    return _gain_gap(gain, set(exposed), list(tasks))


def permutation_p(model_pp: dict, base_pp: dict, exposed, tasks, n_perm: int = N_PERM, seed: int = SEED) -> float:
    """Two-sided permutation p-value for diff_in_diff, relabelling which tasks count as exposed."""
    tasks = list(tasks)
    gain = {t: int(bool(model_pp[t])) - int(bool(base_pp[t])) for t in tasks}
    obs = abs(_gain_gap(gain, set(exposed), tasks))
    m = len(set(exposed) & set(tasks))
    rng = random.Random(seed)
    hits = sum(1 for _ in range(n_perm) if abs(_gain_gap(gain, set(rng.sample(tasks, m)), tasks)) >= obs - 1e-12)
    return (hits + 1) / (n_perm + 1)


# ---------------------------------------------------------------- I/O

def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _late_candidates() -> tuple[list[dict], dict[int, dict]]:
    """manual_pairs_late.psv: split|row_index|he|class|eq|uncertain|note|noted_by -> candidates + verdicts."""
    from data_gen.round4_v3_exposure_audit import normalize_export_row

    lines = [l for l in (EVID / "manual_pairs_late.psv").read_text().splitlines() if l.strip()]
    keys: dict[str, list[str]] = {}
    cands, verdicts = [], {}
    for i, line in enumerate(lines):
        sp, ri, he, cls, eq, unc, note, noted = line.split("|")
        if sp not in keys:
            raw = (EXPORTS / f"{sp}.jsonl").read_text().splitlines()
            keys[sp] = [normalize_export_row(json.loads(x), split=sp, row_index=j)["content_key"]
                        for j, x in enumerate(raw)]
        ck = keys[sp][int(ri)]
        rows = [j for j, k in enumerate(keys[sp]) if k == ck]
        src = json.loads((EXPORTS / f"{sp}.jsonl").read_text().splitlines()[int(ri)]).get("source")
        cands.append({"split": sp, "content_key": ck, "he": he, "row_indices": rows, "copies": len(rows),
                      "source": src, "signals": {"manual_late": {"row_index": int(ri), "noted_by": noted}}})
        verdicts[i] = _verdict(cls, eq, unc, note)
    return cands, verdicts


def aggregate() -> dict:
    sec1 = build_adjudication(_jsonl(EVID / "candidates.jsonl"),
                              parse_verdicts((EVID / "verdicts_section1.psv").read_text().splitlines()), "section1")
    supp = build_adjudication(_jsonl(EVID / "supplementary_candidates.jsonl"),
                              parse_verdicts((EVID / "verdicts_supplementary.psv").read_text().splitlines()),
                              "supplementary")
    late_c, late_v = _late_candidates()
    late = build_adjudication(late_c, late_v, "manual_late")
    seen = {(r["split"], r["content_key"], r["he"]) for r in sec1 + supp}
    dup = [r for r in late if (r["split"], r["content_key"], r["he"]) in seen]
    if dup:
        raise ValueError(f"manual_late pairs already adjudicated: {[(r['split'], r['he']) for r in dup]}")
    records = sec1 + supp + late
    with open(EVID / "adjudication.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n")

    ex_all = exposure_lists(records)
    ex_sec1 = exposure_lists(sec1)
    exposure = {"union": ex_all, "section1_only": ex_sec1,
                "added_by_supplementary": {s: {lvl: sorted(set(ex_all[s][lvl]) - set(ex_sec1[s][lvl]), key=_he_num)
                                               for lvl in ex_all[s]} for s in ex_all}}
    (EVID / "exposure.json").write_text(json.dumps(exposure, indent=1) + "\n")

    def counts(rs, key):
        c = defaultdict(Counter)
        for r in rs:
            c[r[key]][r["class"]] += 1
        return {k: dict(sorted(v.items())) for k, v in sorted(c.items())}

    summary = {
        "pairs": len(records), "by_origin": counts(records, "origin"), "by_split": counts(records, "split"),
        "uncertain_pairs": Counter(r["class"] for r in records if r["uncertain"]),
        "generic_equivalent_pairs": sum(1 for r in records if r["class"] == "generic" and r["equivalent"]),
        "exposed_task_counts": {s: {lvl: len(v) for lvl, v in ex_all[s].items()} for s in ex_all},
        "exposed_task_counts_section1_only": {s: {lvl: len(v) for lvl, v in ex_sec1[s].items()} for s in ex_sec1},
        "derived_row_copies_training": sum(r["copies"] for r in records
                                           if r["split"] in TRAINING and SEVERITY[r["class"]] >= 2),
    }
    (EVID / "adjudication_summary.json").write_text(json.dumps(summary, indent=1, default=dict) + "\n")
    return summary


def _per_problem(name: str) -> dict:
    d = json.loads((RESULTS / f"{name}.json").read_text())
    return d["benchmarks"]["humaneval_swift"]["per_problem_passed"]


def sensitivity() -> dict:
    tasks = [json.loads(l)["name"] for l in HE_PATH.read_text().splitlines() if l.strip()]
    ex = json.loads((EVID / "exposure.json").read_text())["union"]
    sets = {
        "strict": ex["training"]["strict"], "broad": ex["training"]["broad"],
        "strict_certain": ex["training"]["strict_certain"],
        "strict_incl_val": sorted(set(ex["training"]["strict"]) | set(ex["sft_val"]["strict"]), key=_he_num),
        "broad_incl_val": sorted(set(ex["training"]["broad"]) | set(ex["sft_val"]["broad"]), key=_he_num),
    }
    out = {"n_tasks": len(tasks), "sets": {k: len(v) for k, v in sets.items()}, "models": {}, "did": {}}
    for name, label in {**V3_MODELS, **REFERENCES}.items():
        pp = _per_problem(name)
        if set(pp) != set(tasks):
            raise ValueError(f"{name}: per_problem_passed task set differs from HumanEval-Swift")
        row = {"label": label, "kind": "v3" if name in V3_MODELS else "reference", "all": subset_pass(pp, tasks)}
        for s, members in sets.items():
            row[f"exposed_{s}"] = subset_pass(pp, members)
            row[f"unexposed_{s}"] = subset_pass(pp, [t for t in tasks if t not in set(members)])
        out["models"][name] = row
    for name, base in SAME_FAMILY_BASE.items():
        m, b = _per_problem(name), _per_problem(base)
        out["did"][name] = {
            s: {"did": diff_in_diff(m, b, sets[s], tasks), "p": permutation_p(m, b, sets[s], tasks)}
            for s in ("strict", "broad")
        }
    (EVID / "sensitivity.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("step", choices=("aggregate", "sensitivity"))
    args = ap.parse_args()
    res = aggregate() if args.step == "aggregate" else sensitivity()
    print(json.dumps(res if args.step == "aggregate" else {"sets": res["sets"], "did": res["did"]},
                     indent=1, default=dict))


if __name__ == "__main__":
    main()
