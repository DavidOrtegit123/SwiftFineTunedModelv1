"""Full-v3 coverage screen of the frozen calibrated tier (offline, $0, in memory).

The tier generator's near-duplicate index held only the two Round 3 DeepSeek files. This screen checks both views of
every frozen tier family against the full v3 corpus that trained the release (SFT train, SFT validation and RL
problems, hash-pinned by the full exposure audit), with the same `CorpusDedupIndex` checks and thresholds.

Outputs are private. The aggregate holds counts only. Per-family details are kept for `dev_cal` alone, so its hits can
be classified; `sealed_cal` is counted and never itemized. The frozen manifest and Stage 6 results are not changed.

    uv run --offline --no-sync python -m data_gen.round4_tier_v3_screen \
        --runs data/synth/round4/cal_tier_private/full_1 data/synth/round4/cal_tier_private/full_1_cont \
        --out data/synth/round4/cal_tier_private/v3_screen
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

from data_gen.dedup import CorpusDedupIndex, fingerprint_record
from data_gen.round4_split import SplitManifestError, design_a_row_sha256
from data_gen.round4_tier_spec import FORMS, SPLITS
from data_gen.round4_tier_split import load_tier_runs

REPO = Path(__file__).resolve().parents[1]
SCREEN_SCHEMA_VERSION = "round4.cal_tier.v3_screen.v1"
FULL_V3_DIR = REPO / "data/synth/round3/swift_data_v3"
# Pinned before any scan by the full v3 exposure audit (checkpoint9_v3_exposure_full/recovered_sha256.json).
FULL_V3_PINS: dict[str, str] = {
    "sft_train.jsonl": "ceaa43417f2cea1b367c8a231e314e02033bd2e7979a2e5f86f0e0c22509839f",
    "sft_val.jsonl": "591426aec260683fa9b7c8748a393b2f003f5e58e0d3b180e01be77e7b14ac90",
    "rl_problems.jsonl": "3177bf497fbb28ca3f1fac815f26b4b4b223177c9701f5c2965399f6454e8978",
}
VIEWS = ("sft", "rl")


class V3ScreenError(RuntimeError):
    pass


def build_full_v3_index(v3_dir: Path = FULL_V3_DIR, pins: dict[str, str] | None = None
                        ) -> tuple[CorpusDedupIndex, dict[str, int]]:
    """Verify every pinned file's SHA-256 before reading it, then index all rows. Fails closed."""
    pins = FULL_V3_PINS if pins is None else pins
    index = CorpusDedupIndex()
    counts: dict[str, int] = {}
    for name in sorted(pins):
        path = Path(v3_dir) / name
        if not path.is_file():
            raise V3ScreenError(f"missing v3 corpus file {name}")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != pins[name]:
            raise V3ScreenError(f"{name} does not match its pinned SHA-256")
        rows = [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]
        if not rows:
            raise V3ScreenError(f"{name} is empty")
        for i, r in enumerate(rows):
            index.add_record(r, label=f"{name}:{r.get('id') or r.get('problem_id') or i}")
        counts[name] = len(rows)
    return index, counts


def frozen_tier_families(manifest: dict[str, Any], run_dirs: list[Path]) -> dict[str, dict[str, Any]]:
    """family id -> {split, form, member_id, sft, rl} for every frozen family, both views hash-checked."""
    try:
        sft, rl, _ = load_tier_runs([Path(d) for d in run_dirs])
    except SplitManifestError as e:
        raise V3ScreenError(f"tier runs refused: {e}") from None
    views = {"sft": {r["id"]: r for r in sft}, "rl": {r["id"]: r for r in rl}}
    out: dict[str, dict[str, Any]] = {}
    for fid in sorted(manifest["families"]):
        meta = manifest["families"][fid]
        fam = {"split": meta["split"], "form": meta["form"], "member_id": meta["member_id"]}
        for v in VIEWS:
            r = views[v].get(meta["member_id"])
            if r is None or design_a_row_sha256(r) != meta["representative_sha256"][v]:
                raise V3ScreenError(f"{fid}: {v} row missing or changed since the freeze")
            fam[v] = r
        out[fid] = fam
    return out


def _empty() -> dict[str, int]:
    return {"families": 0, "families_hit": 0}


def screen_families(families: dict[str, dict[str, Any]], index: CorpusDedupIndex
                    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """(aggregate counts, dev_cal hit details). Sealed families are counted only."""
    by_split = {s: _empty() for s in SPLITS}
    by_split_form = {s: {f: _empty() for f in FORMS} for s in SPLITS}
    reason_kinds: dict[str, Counter] = {s: Counter() for s in SPLITS}
    corpus_files: dict[str, Counter] = {s: Counter() for s in SPLITS}
    dev_hits: list[dict[str, Any]] = []
    views_screened = 0
    for fid in sorted(families):
        fam = families[fid]
        split, form = fam["split"], fam["form"]
        if split not in by_split or form not in FORMS:
            raise V3ScreenError(f"family with unknown split or form: {split}/{form}")
        matches = []
        for v in VIEWS:
            if v not in fam:
                raise V3ScreenError(f"a {split} family lacks its {v} view")
            fp = fingerprint_record(fam[v], label=f"tier:{v}", prompt_ngram_n=index.prompt_ngram_n,
                                    code_ngram_n=index.code_ngram_n)
            views_screened += 1
            for idx, reason in index.find_matches(fp):
                label = index.entries[idx].label
                matches.append({"view": v, "reason": reason, "corpus_file": label.split(":", 1)[0],
                                "corpus_label": label})
        by_split[split]["families"] += 1
        by_split_form[split][form]["families"] += 1
        if not matches:
            continue
        by_split[split]["families_hit"] += 1
        by_split_form[split][form]["families_hit"] += 1
        reason_kinds[split].update({m["reason"].split(":", 1)[0] for m in matches})
        corpus_files[split].update({m["corpus_file"] for m in matches})
        if split == "dev_cal":
            dev_hits.append({"split": split, "family_id": fid, "member_id": fam["member_id"], "form": form,
                             "matches": matches})
    agg = {"schema_version": SCREEN_SCHEMA_VERSION, "views_screened": views_screened, "by_split": by_split,
           "by_split_form": by_split_form,
           "reason_kinds": {s: dict(sorted(c.items())) for s, c in reason_kinds.items()},
           "corpus_files": {s: dict(sorted(c.items())) for s, c in corpus_files.items()}}
    return agg, dev_hits


def write_private(out_dir: Path, aggregate: dict[str, Any], dev_hits: list[dict[str, Any]]) -> None:
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise V3ScreenError(f"{out_dir} already exists; the screen does not overwrite")
    out_dir.mkdir(parents=True, mode=0o700)
    os.chmod(out_dir, 0o700)
    for name, data in (("aggregate.json", json.dumps(aggregate, indent=2, sort_keys=True) + "\n"),
                       ("dev_hits.jsonl", "".join(json.dumps(h, sort_keys=True) + "\n" for h in dev_hits))):
        fd = os.open(out_dir / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(data)
        os.chmod(out_dir / name, 0o600)


def main(argv: list[str] | None = None) -> None:
    from eval.round4_tier_eval import _load_config, load_frozen_tier_manifest
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--runs", nargs="+", type=Path, required=True, help="frozen tier run directories in slot order")
    p.add_argument("--out", type=Path, required=True, help="new private output directory")
    a = p.parse_args(argv)
    manifest = load_frozen_tier_manifest(_load_config())
    families = frozen_tier_families(manifest, a.runs)
    index, counts = build_full_v3_index()
    agg, dev_hits = screen_families(families, index)
    agg |= {"manifest_hash": manifest["manifest_hash"], "v3_rows_indexed": counts, "v3_pins": FULL_V3_PINS}
    write_private(a.out, agg, dev_hits)
    print(json.dumps({k: agg[k] for k in ("views_screened", "by_split", "by_split_form", "reason_kinds",
                                          "corpus_files", "v3_rows_indexed")}, indent=2))


if __name__ == "__main__":
    main()
