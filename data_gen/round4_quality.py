"""Offline checkpoint 4 review. Never assigns, scores, generates, or modifies source rows."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

from data_gen.dedup import file_sha256
from data_gen.round4_lineage import (
    _audit_overlaps, _read_jsonl, _verify_checkpoint, reconcile_continuation, validate_record_lineage_strict,
)
from data_gen.round4_split import cluster_candidate_families, verify_manifest_integrity
from eval.round4_eval import verify_eval_config

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_HASH = "6825763ef94cce93e1056484efe7ccb22920fdda790336b371c5a7912e738c32"
FLAGS_HASH = "093f1a073d21eca28e76e5a8613b8c13c4ee37b5e2c09f813a5541fb7d37d3c3"
TRACKS = ("algo_unit", "context_unit")


def review_families(families: list[dict], flags: list[dict]) -> tuple[list[dict], dict]:
    """Apply dispositions to whole clusters, including variants with different source IDs."""
    by_member = {row["id"]: family for family in families for row in family["members"]}
    if len(by_member) != sum(len(f["members"]) for f in families):
        raise ValueError("Duplicate candidate ID")
    excluded, pending = set(), set()
    for flag in flags:
        family = by_member.get(flag["id"])
        if not family or family["family_id"] != flag["family_id"]:
            raise ValueError(f"Unknown or mismatched quality flag for {flag['id']}")
        if flag["decision"] not in ("exclude", "quarantine"):
            raise ValueError("Unrecognized review decision")
        target = excluded if flag["decision"] == "exclude" else pending
        target.add(family["family_id"])
    kept = [f for f in families if f["family_id"] not in excluded | pending]
    counts = Counter(f["track"] for f in kept if f["eligible_for_holdout"])
    gaps = {t: max(0, 100 - counts[t]) for t in TRACKS}
    return kept, {
        "families": len(kept), "rows": sum(len(f["members"]) for f in kept),
        "excluded_families": len(excluded), "quarantined_families": len(pending - excluded),
        "eligible": {t: counts[t] for t in TRACKS}, "deficits": gaps,
        "track_minimum_met": not any(gaps.values()),
    }


def check_pairs(sft: list[dict], rl: list[dict], repairs: list[dict]) -> None:
    sources = {row["id"]: row for row in sft}
    if len(sources) != len(sft) or len(rl) != len(sft) or {r["id"] for r in rl} != sources.keys():
        raise ValueError("SFT and RL IDs are not one-to-one")
    fields = ("root_id", "root_fingerprint", "family_id", "track", "category", "user",
              "context", "tests", "prompt_hash", "repaired", "train_only", "independently_verified")
    for row in rl:
        source = sources[row["id"]]
        validate_record_lineage_strict(source)
        validate_record_lineage_strict(row)
        if (any(row[k] != source[k] for k in fields) or row["kind"] != "unit_assert"
                or source["verified"] != "compile_and_test_deterministic"
                or sha256(row["user"].encode()).hexdigest()[:16] != row["prompt_hash"]):
            raise ValueError(f"Invalid pair {row['id']}")
    if Counter(r["parent_id"] for r in repairs) != Counter(r["id"] for r in sft if r["repaired"]):
        raise ValueError("Repair parent mismatch")
    for row in repairs:
        validate_record_lineage_strict(row)
        if row["family_id"] != sources[row["parent_id"]]["family_id"] or not row["train_only"]:
            raise ValueError("Invalid repair lineage")


def review_checkpoint4(*, resuming: bool = False) -> dict:
    base = ROOT / "data/synth/round4"
    snap = base / "checkpoint4_snapshot"
    flags_path = base / "checkpoint4_review/quality_flags.jsonl"
    if file_sha256(snap / "sha256.json") != SNAPSHOT_HASH or file_sha256(flags_path) != FLAGS_HASH:
        raise ValueError("Checkpoint or quality decisions changed")
    files = json.loads((snap / "sha256.json").read_bytes())
    _verify_checkpoint(base, 4, SNAPSHOT_HASH, resuming)
    rules = json.loads((ROOT / "configs/round4_split_manifest.json").read_bytes())
    config = json.loads((ROOT / "configs/round4_eval_config.json").read_bytes())
    verify_manifest_integrity(rules)
    verify_eval_config(config)
    if (rules["manifest_hash"] != "86727ed20ea0d847dafd7ff5ebad733d24c7b740a0db872e4b636f82178b0c6b"
            or rules["eval_config"]["config_hash"] != config["config_hash"]):
        raise ValueError("Expected the original unassigned, locked rules")
    history = reconcile_continuation(snap, snap / "r4_batch4_queue.jsonl")
    pairs = {}
    for kind in ("sft", "rl", "repairs"):
        if history[kind] != _read_jsonl(snap / f"r4_continuation_reconciled_{kind}.jsonl"):
            raise ValueError(f"Derived {kind} changed")
        pairs[kind] = _read_jsonl(snap / f"r4_pilot_reconciled_{kind}.jsonl") + history[kind]
    check_pairs(**pairs)
    families = cluster_candidate_families(pairs["sft"], strict_lineage=True)
    eligible = [r for f in families if f["eligible_for_holdout"] for r in f["members"]]
    for row in eligible:
        if (row["independent_status"] != "indep_pass" or not row["independent_verifier"]
                or row["context"] not in row["user"] or not re.search(r"\bassert\s*\(", row["tests"])):
            raise ValueError(f"Missing verification, context or assertions for {row['id']}")
        if row["track"] == "algo_unit":
            names = re.findall(r"\bfunc\s+(\w+)", row["assistant"])
            if not any(n in row["user"] and n in row["tests"] for n in names):
                raise ValueError(f"Cannot identify tested entry point for {row['id']}")
    prior = [dict(r, decision="exclude") for batch in (3, 4)
             for r in _read_jsonl(snap / f"r4_batch{batch}_review_queue.jsonl")
             if r["training_review"] == "exclude"]
    flags = _read_jsonl(flags_path)
    _, baseline = review_families(families, prior)
    _, confirmed = review_families(families, prior + [r for r in flags if r["decision"] == "exclude"])
    _, reviewed = review_families(families, prior + flags)
    _audit_overlaps(pairs["sft"])
    return {
        "checkpoint_sha256": SNAPSHOT_HASH, "quality_flags_sha256": FLAGS_HASH,
        "verified_files": len(files), "pairs": len(pairs["sft"]), "repairs": len(pairs["repairs"]),
        "input_families": len(families), "eligible_members_screened": len(eligible),
        "public_and_v3_hits": 0, "prior_exclusions": baseline, "confirmed_exclusions": confirmed,
        "after_quarantine": reviewed, "assignments_written": 0, "sealed_locked": True,
    }


if __name__ == "__main__":
    result = review_checkpoint4()
    print(json.dumps(result, indent=2))
    if not result["after_quarantine"]["track_minimum_met"]:
        raise SystemExit("STOP: insufficient eligible families. Do not redistribute across tracks.")
