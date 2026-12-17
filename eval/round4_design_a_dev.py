"""Round 4 Design A private-dev problems: the 50 canonical RL-view representatives (offline, fail closed).

The scorer binds every dev problem to the manifest's RL-view `representative_sha256`, but the dataset export writes
only training RL rows. This module routes the original paired inputs through the builder's Design A routing (which
re-checks the frozen clean-view hashes, membership, view pairing and train/holdout isolation), keeps only the
private_dev canonical representatives, and verifies each one against the manifest. Sealed rows are routed in memory
only, exactly as in the dataset build, and are never returned or written.

Private outputs (problems, completions, task-level reports) may only be written outside the repository or to a
git-ignored path in it, never over an existing file, never under data/eval, configs or checkpoints. Files are 0600.

    uv run --offline python -m eval.round4_design_a_dev \\
        --sft SFT.jsonl --rl RL.jsonl --split-manifest data/synth/round4/design_a_private/split.json \\
        --out data/synth/round4/design_a_private/dev_eval/dev_problems.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from collections import Counter
from pathlib import Path

from data_gen import round4_dataset_builder as B
from data_gen.round4_split import DESIGN_A_TRACK_QUOTAS, design_a_row_sha256

REPO = Path(__file__).resolve().parents[1]
DEV_SPLIT = "private_dev"


class DevProblemError(ValueError):
    """Fail-closed refusal of a dev problem set or a private output path."""


# ---------------------------------------------------------------------------------------------- private outputs

def check_private_out(path: Path, repo: Path = REPO) -> Path:
    """Refuse a path that exists, sits under a frozen location, or would be tracked by git."""
    p = Path(path).expanduser().resolve()
    if p.exists():
        raise DevProblemError(f"refusing to overwrite {p}")
    root = repo.resolve()
    if p.is_relative_to(root):
        rel = p.relative_to(root)
        if any(rel.is_relative_to(f) for f in B.FORBIDDEN_OUT):
            raise DevProblemError(f"{rel} is under a frozen location {B.FORBIDDEN_OUT}")
        r = subprocess.run(["git", "-C", str(root), "check-ignore", "-q", str(rel)],
                           capture_output=True)
        if r.returncode != 0:
            raise DevProblemError(f"{rel} is not git-ignored; private outputs must never be tracked")
    return p


def write_private(path: Path, data: bytes, repo: Path = REPO) -> Path:
    """Create the file exclusively with mode 0600 (parent created 0700)."""
    p = check_private_out(path, repo)
    p.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    return p


# ---------------------------------------------------------------------------------------------- selection

def dev_representatives(manifest: dict) -> dict[str, str]:
    """Canonical representative id -> canonical family id, for private_dev only."""
    return {m["canonical_holdout_member_id"]: fid for fid, m in manifest["families"].items()
            if m["split"] == DEV_SPLIT}


def select_dev_problems(sft: list[dict], rl: list[dict], manifest: dict) -> list[dict]:
    """The private_dev canonical RL rows, unchanged and sorted by id, each bound to its manifest hash."""
    v = B.check_schema(sft, rl)
    if v:
        raise DevProblemError(f"schema refused ({len(v)}): " + "; ".join(v[:20]))
    splits, v, _ = B.assign_splits_design_a(sft, rl, manifest)
    if v:
        raise DevProblemError(f"Design A routing refused ({len(v)}): " + "; ".join(v[:20]))
    fams = manifest["families"]
    reps = dev_representatives(manifest)
    found: dict[str, dict] = {}
    for r in splits["rl_held_back"]:
        if r["id"] in reps:
            if r["id"] in found:
                raise DevProblemError(f"duplicate RL row for dev representative {r['id']}")
            found[r["id"]] = r
    missing = sorted(set(reps) - set(found))
    if missing:
        raise DevProblemError(f"{len(missing)} private_dev representatives have no RL row")
    problems = []
    for rid in sorted(reps):
        row, meta = found[rid], fams[reps[rid]]
        if design_a_row_sha256(row) != meta["representative_sha256"]["rl"]:
            raise DevProblemError(f"dev representative {rid} differs from its manifest-bound RL row")
        if row.get("track") != meta["track"]:
            raise DevProblemError(f"dev representative {rid} track {row.get('track')!r} != {meta['track']!r}")
        if row.get("kind") != "unit_assert" or not str(row.get("tests") or "").strip():
            raise DevProblemError(f"dev representative {rid} is not a unit_assert problem with tests")
        problems.append(row)
    counts = dict(Counter(r["track"] for r in problems))
    if counts != DESIGN_A_TRACK_QUOTAS[DEV_SPLIT]:
        raise DevProblemError(f"dev track counts {counts} != {DESIGN_A_TRACK_QUOTAS[DEV_SPLIT]}")
    sealed = B.sealed_identifiers(manifest)
    leaks = B.sealed_leak_violations({"dev_problems": B.jsonl_bytes(problems)}, sealed)
    if any(r["id"] in sealed or r["family_id"] in sealed for r in problems) or leaks:
        raise DevProblemError("a sealed_test identifier reached the dev problem set")
    return problems


def load_dev_problems(path: Path, manifest: dict) -> dict[str, dict]:
    """Read a written dev problem file and re-verify it is exactly the manifest's bound representatives."""
    rows = B.read_jsonl(Path(path))
    reps = dev_representatives(manifest)
    by_id = {r.get("id"): r for r in rows}
    if len(by_id) != len(rows) or set(by_id) != set(reps):
        raise DevProblemError("dev problem file is not exactly the private_dev canonical representatives")
    for rid, row in by_id.items():
        if design_a_row_sha256(row) != manifest["families"][reps[rid]]["representative_sha256"]["rl"]:
            raise DevProblemError(f"dev problem {rid} differs from its manifest-bound RL row")
    return by_id


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sft", type=Path, action="append", required=True, help="SFT view input (repeatable)")
    ap.add_argument("--rl", type=Path, action="append", required=True, help="RL view input (repeatable)")
    ap.add_argument("--split-manifest", type=Path, required=True)
    ap.add_argument("--design-a-config", type=Path, default=B.DESIGN_A_CONFIG)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    check_private_out(a.out)
    manifest = B.load_design_a_manifest(a.split_manifest, a.design_a_config)
    sft = [r for p in a.sft for r in B.read_jsonl(p)]
    rl = [r for p in a.rl for r in B.read_jsonl(p)]
    problems = select_dev_problems(sft, rl, manifest)
    blob = B.jsonl_bytes(problems)
    out = write_private(a.out, blob)
    print(json.dumps({"out": str(out), "sha256": B.sha256_bytes(blob), "problems": len(problems),
                      "tracks": dict(sorted(Counter(r["track"] for r in problems).items())),
                      "manifest_hash": manifest["manifest_hash"]}, indent=1))


if __name__ == "__main__":
    main()
