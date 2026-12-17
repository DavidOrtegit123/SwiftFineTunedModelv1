"""Round 4 A100 training dataset builder and preflight validator (offline, $0, fail closed).

Assembles explicit, already-cleared JSONL inputs into the three files the Colab trainers read
(`sft_train.jsonl`, `sft_val.jsonl`, `rl_problems.jsonl`) plus `dataset_manifest.json`. It never clears a row: it
re-checks every invariant and stops, writing nothing, on any violation.

Hard invariants (any violation stops the build):

* **Schema.** Every row has a non-empty string `id`, `family_id`, `source`, `system`, `user`, a bool `train_only`
  and, if present, a bool `holdout_eligible`. SFT rows have a non-empty `assistant`. RL rows are `unit_assert`
  (non-empty `tests`) or `multipl_e` (a `problem` object). Ids are unique per kind.
* **Holdout.** Rows whose family is in the optional holdout list go to `sft_val.jsonl`; a `train_only=True` or
  `holdout_eligible=False` row in such a family stops the build, as does a listed family with no SFT row. RL rows of
  holdout families are held back from `rl_problems.jsonl`. Train and holdout share zero `family_id`s.
* **Design A routing** (`--split-manifest`, instead of `--holdout-families`). One verified, populated Design A
  manifest, bound by its rules hash to `configs/round4_eval_config_design_a.json`, routes both views. Every row id
  must be a manifest member whose source `family_id` maps to the same canonical component; unknown, inconsistent or
  conflicting membership stops the build. Only the canonical representative of each private_dev family enters
  `sft_val.jsonl` (its bytes bound by hash); other dev members and every sealed_test member are excluded from all
  outputs. No sealed id or family (canonical or source) may appear in any output or in the dataset manifest.
* **Held-out evaluation.** `data_gen.dedup.HeldOutDedup` (fails closed on missing eval files) and detector v2
  (`verify_pins()` + `load_frozen_prep()`, frozen spec) on every SFT and RL row; any contamination or any detector
  restriction other than `none` stops the build. Only --reuse-checkpoint10-verdicts can resolve
  detector-only hits on unchanged, paired checkpoint 10 records from kept families.
* **SFT masking.** `scripts.colab_phase2_sft.tokenize_sft_examples` on 100% of SFT rows (thinking off): the prompt
  tokens must be an exact prefix of the full conversation and every row must fit `max_seq_len`.
* **RL markers.** Tests and context never mention a repository pass-marker prefix, and assembling each
  `unit_assert` row with a fresh per-job secret marker yields exactly one marker, printed on a fresh line last.

    uv run --offline --with torch --with transformers python -m data_gen.round4_dataset_builder \\
        --sft A_sft.jsonl --sft B_sft.jsonl --rl A_rl.jsonl --rl B_rl.jsonl \\
        [--reuse-checkpoint10-verdicts] [--holdout-families families.json | --split-manifest design_a.json] \\
        --out-dir OUT [--dry-run]
    uv run --offline python -m data_gen.round4_dataset_builder --launcher-check
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import io
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
BUILDER_VERSION = "r4-dataset-builder-v2"
DESIGN_A_CONFIG = ROOT / "configs/round4_eval_config_design_a.json"
TOKENIZER_DIR = ROOT / "checkpoints/release/bf16"
MAX_SEQ_LEN = 2048
OUTPUT_FILES = ("sft_train.jsonl", "sft_val.jsonl", "rl_problems.jsonl")
MANIFEST_NAME = "dataset_manifest.json"
# Locations a build may never write into: frozen evaluation data, frozen configs and locks, released checkpoints.
FORBIDDEN_OUT = ("data/eval", "configs", "checkpoints")
RL_KINDS = ("unit_assert", "multipl_e")
# Accepted `pass_marker` metadata: the GRPO reward always draws a fresh per-job marker and ignores this field.
PASS_MARKER_FIELD_VALUES = ("per_job_secret_v2", "__SWIFT_UNIT_PASS__")
LAUNCHER_ENTRYPOINTS = ("scripts/colab_phase2_sft.py", "scripts/colab_phase3_grpo.py", "scripts/colab_soup_sweep.py",
                        "scripts/colab_scale_run_all.py", "scripts/colab_r4_smoke_profile.py")
LOCAL_PACKAGES = ("scripts", "eval", "data_gen")
SUBPROCESS_MODULE_RE = re.compile(r"(?:scripts|eval|data_gen)(?:\.[A-Za-z_]\w*)+")
SUBPROCESS_PATH_RE = re.compile(r"(?:scripts|eval|data_gen)/[\w/]+\.py")


class BuildError(SystemExit):
    """Fail-closed stop; carries every violation found."""

    def __init__(self, violations: list[str]):
        self.violations = violations
        shown = "\n  ".join(violations[:50])
        more = f"\n  … {len(violations) - 50} more" if len(violations) > 50 else ""
        super().__init__(f"round4 dataset build refused ({len(violations)} violations):\n  {shown}{more}")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def jsonl_bytes(rows: list[dict]) -> bytes:
    return "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    for k, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError as e:
            raise BuildError([f"{path}:{k + 1}: invalid JSON ({e.msg})"])
        if not isinstance(r, dict):
            raise BuildError([f"{path}:{k + 1}: row is not an object"])
        rows.append(r)
    return rows


def load_holdout_families(path: Path | None) -> list[str]:
    """A JSON list of family ids, a JSON object with `family_ids`, or one id per line."""
    if path is None:
        return []
    text = path.read_text(encoding="utf-8")
    try:
        obj = json.loads(text)
        ids = obj["family_ids"] if isinstance(obj, dict) else obj
    except json.JSONDecodeError:
        ids = [x.strip() for x in text.splitlines() if x.strip() and not x.lstrip().startswith("#")]
    if not isinstance(ids, list) or not all(isinstance(x, str) and x for x in ids):
        raise BuildError([f"{path}: holdout family list must be non-empty strings"])
    if len(set(ids)) != len(ids):
        raise BuildError([f"{path}: duplicate holdout family ids"])
    return sorted(ids)


# ---------------------------------------------------------------- schema and holdout invariants

def _nonempty_str(r: dict, k: str) -> bool:
    return isinstance(r.get(k), str) and bool(r[k].strip())


def check_schema(sft: list[dict], rl: list[dict]) -> list[str]:
    v: list[str] = []
    for kind, rows in (("sft", sft), ("rl", rl)):
        ids = Counter(r.get("id") for r in rows)
        v += [f"{kind}: duplicate id {i!r} x{c}" for i, c in ids.items() if c > 1]
        for r in rows:
            rid = r.get("id")
            for k in ("id", "family_id", "source", "system", "user"):
                if not _nonempty_str(r, k):
                    v.append(f"{kind} {rid}: missing or empty {k!r}")
            if not isinstance(r.get("train_only"), bool):
                v.append(f"{kind} {rid}: 'train_only' must be a bool")
            if "holdout_eligible" in r and not isinstance(r["holdout_eligible"], bool):
                v.append(f"{kind} {rid}: 'holdout_eligible' must be a bool")
            if r.get("train_only") is True and r.get("holdout_eligible") is True:
                v.append(f"{kind} {rid}: train_only=True with holdout_eligible=True")
            if not isinstance(r.get("context", ""), str):
                v.append(f"{kind} {rid}: 'context' must be a string")
            if kind == "sft" and not _nonempty_str(r, "assistant"):
                v.append(f"sft {rid}: missing or empty 'assistant'")
            if kind == "rl":
                if r.get("kind") not in RL_KINDS:
                    v.append(f"rl {rid}: kind {r.get('kind')!r} not in {RL_KINDS}")
                elif r["kind"] == "unit_assert" and not _nonempty_str(r, "tests"):
                    v.append(f"rl {rid}: unit_assert without tests")
                elif r["kind"] == "multipl_e" and not isinstance(r.get("problem"), dict):
                    v.append(f"rl {rid}: multipl_e without a problem object")
                if "pass_marker" in r and r["pass_marker"] not in PASS_MARKER_FIELD_VALUES:
                    v.append(f"rl {rid}: unexpected pass_marker field {r['pass_marker']!r}")
    return v


def holdout_eligible(r: dict) -> bool:
    return r.get("train_only") is False and r.get("holdout_eligible", True) is True


def assign_splits(sft: list[dict], rl: list[dict], holdout: list[str]) -> tuple[dict, list[str]]:
    """Whole-family split. Returns ({sft_train, sft_val, rl_train, rl_held_back}, violations)."""
    hold = set(holdout)
    v: list[str] = []
    sft_fams = {r["family_id"] for r in sft}
    v += [f"holdout family {f} has no SFT row" for f in sorted(hold - sft_fams)]
    for kind, rows in (("sft", sft), ("rl", rl)):
        for r in rows:
            if r["family_id"] in hold and not holdout_eligible(r):
                v.append(f"{kind} {r['id']}: train_only/holdout-ineligible row in holdout family {r['family_id']}")
    out = {"sft_train": [r for r in sft if r["family_id"] not in hold],
           "sft_val": [r for r in sft if r["family_id"] in hold],
           "rl_train": [r for r in rl if r["family_id"] not in hold],
           "rl_held_back": [r for r in rl if r["family_id"] in hold]}
    train_fams = {r["family_id"] for r in out["sft_train"] + out["rl_train"]}
    val_fams = {r["family_id"] for r in out["sft_val"] + out["rl_held_back"]}
    v += [f"family {f} on both sides of the split" for f in sorted(train_fams & val_fams)]
    if any(not holdout_eligible(r) for r in out["sft_val"] + out["rl_held_back"]):
        v.append("train_only row reached the holdout side")
    return out, v


# ---------------------------------------------------------------- Design A routing (one populated manifest)

def load_design_a_manifest(path: Path, config_path: Path = DESIGN_A_CONFIG) -> dict:
    """The populated Design A manifest, verified against the rules hash the Design A scoring config binds."""
    from data_gen.round4_split import SplitManifestError, verify_design_a_manifest
    from eval.round4_eval import EvalConfigError
    from eval.round4_eval_v2 import verify_eval_config_design_a
    try:
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        verify_eval_config_design_a(cfg, require_sealed_locked=True)
        manifest = json.loads(path.read_text(encoding="utf-8"))
        verify_design_a_manifest(manifest, populated=True,
                                 expected_rules_hash=cfg["provenance"]["split_rules_hash"])
    except (OSError, json.JSONDecodeError, KeyError, EvalConfigError, SplitManifestError) as e:
        raise BuildError([f"Design A split manifest refused: {type(e).__name__}: {e}"])
    return manifest


def sealed_identifiers(manifest: dict) -> set[str]:
    """Every sealed_test member id, canonical family id and source family id."""
    out: set[str] = set()
    for fid, m in manifest["families"].items():
        if m["split"] == "sealed_test":
            out |= {fid, *m["member_ids"], *m["source_family_ids"]}
    return out


def assign_splits_design_a(sft: list[dict], rl: list[dict], manifest: dict) -> tuple[dict, list[str], dict]:
    """Route both views by the manifest. Returns ({sft_train, sft_val, rl_train, rl_held_back}, violations, info)."""
    from data_gen.round4_split import (
        DESIGN_A_PAIRED_FIELDS, design_a_ineligibility, design_a_row_sha256, design_a_view_sha256,
    )
    fams = manifest["families"]
    member_of = {mid: fid for fid, m in fams.items() for mid in m["member_ids"]}
    source_of = {sf: fid for fid, m in fams.items() for sf in m["source_family_ids"]}
    v: list[str] = []
    canon: dict[tuple[str, str], str] = {}
    by_id: dict[str, dict[str, dict]] = {}
    hashes = manifest.get("population_report", {}).get("clean_view_sha256", {})
    for kind, rows in (("sft", sft), ("rl", rl)):
        if design_a_view_sha256(rows) != hashes.get(kind):
            v.append(f"{kind}: input rows differ from the frozen Design A population")
        for r in rows:
            rid, sf = r["id"], r["family_id"]
            fid = member_of.get(rid)
            if fid is None:
                v.append(f"{kind} {rid}: unknown to the Design A manifest")
                continue
            alias = source_of.get(sf)
            if alias != fid:
                v.append(f"{kind} {rid}: conflicting membership (id in {fid}, source family {sf} in {alias})")
                continue
            if "split" in r and r["split"] != fams[fid]["split"]:
                v.append(f"{kind} {rid}: row split {r['split']!r} disagrees with manifest {fams[fid]['split']!r}")
                continue
            canon[kind, rid] = fid
            by_id.setdefault(rid, {})[kind] = r
    for rid, views in sorted(by_id.items()):
        if len(views) == 2:
            bad = [k for k in DESIGN_A_PAIRED_FIELDS if views["sft"].get(k) != views["rl"].get(k)]
            if bad:
                v.append(f"{rid}: sft and rl views disagree on {bad}")

    def split_of(kind: str, r: dict) -> str | None:
        fid = canon.get((kind, r["id"]))
        return fams[fid]["split"] if fid else None

    holdout_rows: dict[str, list[dict]] = {}
    for kind, rows in (("sft", sft), ("rl", rl)):
        for r in rows:
            if split_of(kind, r) in ("private_dev", "sealed_test"):
                holdout_rows.setdefault(canon[kind, r["id"]], []).append(r)
    for fid, rows in sorted(holdout_rows.items()):
        for reason in design_a_ineligibility(rows):
            v.append(f"holdout family {fid}: member rows are not eligible ({reason})")

    dev_reps = {m["canonical_holdout_member_id"]: fid for fid, m in fams.items() if m["split"] == "private_dev"}
    out = {"sft_train": [r for r in sft if split_of("sft", r) == "train"],
           "sft_val": [r for r in sft if split_of("sft", r) == "private_dev" and r["id"] in dev_reps],
           "rl_train": [r for r in rl if split_of("rl", r) == "train"],
           "rl_held_back": [r for r in rl if split_of("rl", r) in ("private_dev", "sealed_test")]}
    have = {r["id"]: r for r in out["sft_val"]}
    for rep_id, fid in sorted(dev_reps.items()):
        if rep_id not in have:
            v.append(f"private_dev family {fid}: canonical representative {rep_id} has no SFT row")
        elif design_a_row_sha256(have[rep_id]) != fams[fid]["representative_sha256"]["sft"]:
            v.append(f"private_dev family {fid}: representative {rep_id} differs from the manifest-bound row")

    # Isolation, checked on ids, canonical families and source families.
    sealed = sealed_identifiers(manifest)
    dev = {x for fid, m in fams.items() if m["split"] == "private_dev"
           for x in (fid, *m["member_ids"], *m["source_family_ids"])}
    for name in ("sft_train", "sft_val", "rl_train"):
        for r in out[name]:
            if r["id"] in sealed or r["family_id"] in sealed:
                v.append(f"{name} {r['id']}: sealed_test id or family reached a trainer input")
            if name != "sft_val" and (r["id"] in dev or r["family_id"] in dev):
                v.append(f"{name} {r['id']}: private_dev id or family reached a training file")
    if any(r["id"] not in dev_reps for r in out["sft_val"]):
        v.append("a non-representative row reached sft_val")
    train_fams = {canon[k, r["id"]] for k, n in (("sft", "sft_train"), ("rl", "rl_train")) for r in out[n]}
    hold_fams = {fid for fid, m in fams.items() if m["split"] != "train"}
    v += [f"family {f} on both sides of the split" for f in sorted(train_fams & hold_fams)]

    n_sealed = sum(1 for kind, rows in (("sft", sft), ("rl", rl)) for r in rows if split_of(kind, r) == "sealed_test")
    info = {"path_role": "design_a", "manifest_hash": manifest["manifest_hash"], "rules_hash": manifest["rules_hash"],
            "split_counts": manifest["split_counts"],
            "dev_representatives_in_sft_val": len(out["sft_val"]),
            "dev_members_excluded": sum(1 for r in sft if split_of("sft", r) == "private_dev") - len(out["sft_val"]),
            "sealed_rows_excluded": n_sealed}
    return out, v, info


def scrub_sealed(obj: Any, sealed: set[str]) -> tuple[Any, int]:
    """Drop list entries naming a sealed identifier from screen reports kept in the dataset manifest."""
    if isinstance(obj, dict):
        out, n = {}, 0
        for k, val in obj.items():
            out[k], m = scrub_sealed(val, sealed)
            n += m
        return out, n
    if isinstance(obj, list):
        out, n = [], 0
        for x in obj:
            flat = x if isinstance(x, list) else [x]
            if any(isinstance(y, str) and y in sealed for y in flat):
                n += 1
                continue
            y, m = scrub_sealed(x, sealed)
            out.append(y)
            n += m
        return out, n
    return obj, 0


def sealed_leak_violations(blobs: dict[str, bytes], sealed: set[str]) -> list[str]:
    """Last guard: no sealed identifier as a JSON string anywhere in what the build writes."""
    v = []
    for name, b in blobs.items():
        text = b.decode("utf-8")
        hits = sorted(x for x in sealed if json.dumps(x, ensure_ascii=False) in text)
        if hits:
            v.append(f"{name}: names {len(hits)} sealed_test identifiers")
    return v


# ---------------------------------------------------------------- held-out evaluation screens

def _dedup_text(r: dict) -> tuple[str, str, str, str]:
    return r.get("user", ""), r.get("assistant", ""), r.get("context", ""), r.get("tests", "")


def heldout_dedup_violations(sft: list[dict], rl: list[dict], dedup=None) -> tuple[list[str], dict]:
    from data_gen.dedup import HeldOutDedup
    dd = dedup or HeldOutDedup()
    v = []
    for kind, rows in (("sft", sft), ("rl", rl)):
        for r in rows:
            u, a, c, t = _dedup_text(r)
            hit, why = dd.check(u, a, context=c, tests=t)
            if hit:
                v.append(f"{kind} {r['id']}: held-out dedup {why}")
    info = {"eval_sources_sha256": getattr(dd, "source_hashes", {}),
            "eval_source_counts": getattr(dd, "source_counts", {})}
    return v, info


# Bind fields outside the normalized detector key too (system text, training flags, etc.).
SNAPSHOT_PREFIXES = (
    "checkpoint6_snapshot/r4_continuation_reconciled",
    "checkpoint6_snapshot/r4_pilot_reconciled",
    "checkpoint7_stage1_snapshot/r4_batch7",
    "checkpoint8_snapshot/r4_batch8",
    "checkpoint9_snapshot/r4_batch9",
)
SNAPSHOT_SHA256 = "5afec4eb46fab5cac967ccead97655af4172922a260a1b48babc8b4312a48b19"


def _review_inputs():
    """Call only after detector.verify_pins() verifies checkpoint 10, including both review files."""
    from data_gen.round4_detector_variants import CP10
    basis = json.loads((CP10 / "round4_screen.json").read_text())
    verdicts = json.loads((CP10 / "round4_screen_review.json").read_text())["reviews"]
    originals = {}
    digest = hashlib.sha256()
    for prefix in SNAPSHOT_PREFIXES:
        for kind in ("sft", "rl"):
            raw = (CP10.parent / f"{prefix}_{kind}.jsonl").read_bytes()
            digest.update(raw)
            for line in raw.splitlines():
                row = json.loads(line)
                originals[row["id"], kind] = row
    if digest.hexdigest() != SNAPSHOT_SHA256:
        raise BuildError(["checkpoint 6–9 snapshot changed"])
    return basis, verdicts, originals


def _strict_review(current: list[dict], inputs: dict, basis: dict, verdicts: list[dict],
                   originals: dict) -> tuple[list[str], dict]:
    from data_gen import round4_detector_v2 as D
    families = basis["families"]
    known = {r["id"] for r in basis["rows"]}
    selected = {r["id"] for r in current if r["id"] in known or r["family"] in families}
    v = []
    for rid in sorted(selected):
        for kind in ("sft", "rl"):
            key = rid, kind
            if key not in inputs or key not in originals or jsonl_bytes([inputs[key]]) != jsonl_bytes([originals[key]]):
                v.append(f"{kind} {rid}: missing or changed checkpoint 10 record")
    reviewed = [r for r in current if r["id"] in selected]
    kept = {f for f, status in families.items() if status["after_review"] == "kept"}
    for fam in sorted({r["family"] for r in reviewed} - kept):
        v.append(f"{fam}: family not kept at checkpoint 10")
    relevant = [x for x in verdicts if x["id"] in selected]
    result = D.resolve_verdicts(relevant, basis["rows"], reviewed, kept)
    if result["problems"] or result["open"] or result["unique_keys"] != len(relevant):
        v.append(f"checkpoint 10 verdicts missing, invalid or ambiguous: {result}")
    return v, result


def detector_v2_violations(sft: list[dict], rl: list[dict], *, reuse_checkpoint10_verdicts=False) -> tuple[list[str], dict]:
    """Always screen both views. Reuse only pinned false-positive verdicts on request."""
    from data_gen import round4_detector_v2 as D
    from data_gen import round4_overlap_screen as scr
    from data_gen.round4_v3_exposure_audit import normalize_export_row
    pins = D.verify_pins()
    prep, spec = D.load_frozen_prep()
    deny = scr.build_denylist(scr.load_adjudication(), scr.load_reviews())
    v, states, current, inputs = [], Counter(), [], {}
    for kind, rows in (("sft", sft), ("rl", rl)):
        for i, r in enumerate(rows):
            ck = normalize_export_row(r, split="sft_train" if kind == "sft" else "rl_problems",
                                      row_index=i)["content_key"]
            res = scr.classify_record(scr.r4_content(r), ck, r["family_id"], deny, {}, prep)
            states[res["restriction"]] += 1
            current.append({"id": r["id"], "family": r["family_id"], "split": kind, "content_key": ck, **res})
            inputs[r["id"], kind] = r
    info = {"version": D.DETECTOR_VERSION, "spec_sha256": spec["spec_sha256"], "pins": pins,
            "restrictions": dict(states), "reuse_checkpoint10_verdicts": reuse_checkpoint10_verdicts}
    resolved = set()
    if reuse_checkpoint10_verdicts:
        issues, resolution = _strict_review(current, inputs, *_review_inputs())
        v.extend(issues)
        info.update(snapshot_sha256=SNAPSHOT_SHA256, verdict_resolution=resolution)
        resolved = set(map(tuple, resolution["resolved"]))
    for row in current:
        if row["restriction"] == "none":
            continue
        tasks = sorted(D.blocking(row["hits"]))
        if (row["restriction"] == "needs_review" and tasks
                and {reason["layer"] for reason in row["reasons"]} == {"detector"}
                and all((row["id"], task) in resolved for task in tasks)):
            continue
        v.append(f"{row['split']} {row['id']}: detector v2 restriction {row['restriction']} {tasks}")
    return v, info


# ---------------------------------------------------------------- SFT prefix and RL marker readiness

def load_tokenizer(tokenizer_dir: Path = TOKENIZER_DIR):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def sft_prefix_violations(rows: list[dict], tokenizer, max_seq_len: int = MAX_SEQ_LEN,
                          tokenize: Callable | None = None) -> tuple[list[str], dict[str, dict]]:
    """Run the trainer's own `tokenize_sft_examples` on each row (thinking off). A shifted prompt boundary
    (ValueError) or a row the trainer would silently skip (too long or empty) is a violation."""
    if tokenize is None:
        from scripts.colab_phase2_sft import tokenize_sft_examples as tokenize
    v, per = [], {}
    for r in rows:
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                out = tokenize([r], tokenizer, thinking="off", max_seq_len=max_seq_len)
        except ValueError as e:
            v.append(f"sft {r['id']}: chat-template prefix mismatch ({e})")
            continue
        if len(out) != 1:
            v.append(f"sft {r['id']}: skipped by the trainer (longer than {max_seq_len} tokens or empty answer)")
            continue
        ids, labels = out[0]
        per[r["id"]] = {"total_tokens": len(ids), "supervised_tokens": sum(1 for x in labels if x != -100)}
    return v, per


def rl_marker_violations(rows: list[dict]) -> list[str]:
    from eval.benchmarks import MARKER_PREFIXES, code_mentions_marker, new_pass_marker
    from scripts.colab_phase1_data import assemble_unit_test_swift
    v = []
    for r in rows:
        for k in ("tests", "context", "user", "system"):
            if code_mentions_marker(str(r.get(k) or "")):
                v.append(f"rl {r['id']}: {k} mentions a pass-marker prefix {MARKER_PREFIXES}")
        if r.get("kind") != "unit_assert":
            continue
        marker = new_pass_marker("__SWIFT_UNIT_PASS")
        src = assemble_unit_test_swift("", r["tests"], context=r.get("context", ""), marker=marker)
        if src.count(marker) != 1 or not src.rstrip("\n").endswith(f'print("\\n{marker}")'):
            v.append(f"rl {r['id']}: per-job marker is not printed exactly once, last, on a fresh line")
    return v


# ---------------------------------------------------------------- launcher import check

def _local_imports(path: Path, repo: Path) -> set[str]:
    """Repo-relative files a script imports from the local packages (module level and inside functions)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    mods: set[str] = set()
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):  # subprocess `-m pkg.mod` / script paths
            s = node.value.strip()
            if SUBPROCESS_MODULE_RE.fullmatch(s):
                mods.add(s)
            elif SUBPROCESS_PATH_RE.fullmatch(s) and (repo / s).is_file():
                out.add(s)
        if isinstance(node, ast.Import):
            mods.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            mods.add(node.module)
            mods.update(f"{node.module}.{a.name}" for a in node.names)
    for m in mods:
        parts = m.split(".")
        if parts[0] not in LOCAL_PACKAGES:
            continue
        for k in range(1, len(parts) + 1):
            base = repo.joinpath(*parts[:k])
            if base.with_suffix(".py").is_file():
                out.add(str(base.with_suffix(".py").relative_to(repo)))
            init = base / "__init__.py"
            if init.is_file():
                out.add(str(init.relative_to(repo)))
    return out


def launcher_import_check(entrypoints: tuple[str, ...] = LAUNCHER_ENTRYPOINTS, repo: Path = ROOT,
                          members: list[str] | None = None) -> dict:
    """Every local module reachable from each entry point (transitively) is inside the launcher archive."""
    if members is None:
        from scripts.make_phase_launcher import bundle_members
        members = bundle_members(repo=repo)
    have = set(members)
    seen: set[str] = set()
    todo = [e for e in entrypoints]
    missing: dict[str, list[str]] = {}
    while todo:
        rel = todo.pop()
        if rel in seen:
            continue
        seen.add(rel)
        p = repo / rel
        if not p.is_file():
            missing.setdefault(rel, []).append("<file not found>")
            continue
        for dep in sorted(_local_imports(p, repo)):
            if dep not in have:
                missing.setdefault(rel, []).append(dep)
            todo.append(dep)
    absent = [e for e in entrypoints if e not in have]
    return {"entrypoints": list(entrypoints), "modules_checked": sorted(seen), "missing": missing,
            "entrypoints_not_bundled": absent, "ok": not missing and not absent}


# ---------------------------------------------------------------- build

@dataclass
class Screens:
    """Injectable screens (tests replace the heavy ones; the CLI always uses the real ones)."""
    dedup: Callable[[list[dict], list[dict]], tuple[list[str], dict]] = heldout_dedup_violations
    detector: Callable[[list[dict], list[dict]], tuple[list[str], dict]] = detector_v2_violations
    sft_prefix: Callable[[list[dict]], tuple[list[str], dict]] | None = None
    launcher: Callable[[], dict] = launcher_import_check
    tokenizer_info: dict = field(default_factory=dict)


def real_sft_prefix(tokenizer_dir: Path = TOKENIZER_DIR, max_seq_len: int = MAX_SEQ_LEN):
    tok = load_tokenizer(tokenizer_dir)
    info = {"tokenizer": str(tokenizer_dir.relative_to(ROOT)) if tokenizer_dir.is_relative_to(ROOT)
            else str(tokenizer_dir),
            "tokenizer_json_sha256": sha256_bytes((tokenizer_dir / "tokenizer.json").read_bytes()),
            "max_seq_len": max_seq_len, "thinking": "off"}
    return (lambda rows: sft_prefix_violations(rows, tok, max_seq_len)), info


def _counts(rows: list[dict], tokens: dict[str, dict] | None = None) -> dict:
    out: dict[str, Any] = {"rows": len(rows), "families": len({r["family_id"] for r in rows})}
    if tokens is not None:
        out["total_tokens"] = sum(tokens[r["id"]]["total_tokens"] for r in rows if r["id"] in tokens)
        out["supervised_tokens"] = sum(tokens[r["id"]]["supervised_tokens"] for r in rows if r["id"] in tokens)
    return out


def _mix(rows: list[dict], key: str) -> dict:
    return dict(sorted(Counter(str(r.get(key, "<absent>")) for r in rows).items()))


def check_out_dir(out_dir: Path, repo: Path = ROOT) -> list[str]:
    o = out_dir.resolve()
    v = []
    for bad in FORBIDDEN_OUT:
        b = (repo / bad).resolve()
        if o == b or b in o.parents:
            v.append(f"out dir {out_dir} is inside protected {bad}/")
    return v


def build(sft_paths: list[Path], rl_paths: list[Path], out_dir: Path, *, holdout_path: Path | None = None,
          dry_run: bool = False, reuse_checkpoint10_verdicts: bool = False, screens: Screens | None = None,
          split_manifest_path: Path | None = None, design_a_config_path: Path = DESIGN_A_CONFIG) -> dict:
    """Validate everything, then (unless dry-run) write the three data files and the manifest. Any violation stops
    before anything is written."""
    if holdout_path is not None and split_manifest_path is not None:
        raise BuildError(["use either --holdout-families or --split-manifest, not both"])
    if screens is None:
        screens = Screens()
    if screens.sft_prefix is None:
        screens.sft_prefix, screens.tokenizer_info = real_sft_prefix()
    v = check_out_dir(out_dir)
    if not sft_paths:
        v.append("no SFT input")
    if not rl_paths:
        v.append("no RL input")
    for p in sft_paths + rl_paths + [x for x in (holdout_path, split_manifest_path) if x]:
        if not p.is_file():
            v.append(f"input missing: {p}")
    if v:
        raise BuildError(v)
    sft = [r for p in sft_paths for r in read_jsonl(p)]
    rl = [r for p in rl_paths for r in read_jsonl(p)]
    holdout = load_holdout_families(holdout_path)
    design_a = load_design_a_manifest(split_manifest_path, design_a_config_path) if split_manifest_path else None
    v = check_schema(sft, rl)
    if v:
        raise BuildError(v)  # later checks index fields the schema guarantees
    if design_a is None:
        splits, sv = assign_splits(sft, rl, holdout)
        routing: dict | None = None
    else:
        splits, sv, routing = assign_splits_design_a(sft, rl, design_a)
    v += sv
    dv, dedup_info = screens.dedup(sft, rl)
    v += dv
    if reuse_checkpoint10_verdicts:
        tv, det_info = detector_v2_violations(sft, rl, reuse_checkpoint10_verdicts=True)
    else:
        tv, det_info = screens.detector(sft, rl)
    v += tv
    pv, tokens = screens.sft_prefix(sft)
    v += pv
    v += rl_marker_violations(rl)
    launch = screens.launcher()
    if not launch["ok"]:
        v.append(f"launcher bundle misses imports: {launch['missing']} {launch['entrypoints_not_bundled']}")
    if not splits["sft_train"] or not splits["rl_train"]:
        v.append("empty sft_train or rl_problems")
    if v:
        raise BuildError(v)

    redacted = 0
    if design_a is not None:
        sealed = sealed_identifiers(design_a)
        det_info, n1 = scrub_sealed(det_info, sealed)
        dedup_info, n2 = scrub_sealed(dedup_info, sealed)
        redacted = n1 + n2
    files = {"sft_train.jsonl": splits["sft_train"], "sft_val.jsonl": splits["sft_val"],
             "rl_problems.jsonl": splits["rl_train"]}
    blobs = {name: jsonl_bytes(rows) for name, rows in files.items()}
    sources = sorted({r["source"] for r in sft + rl})
    per_source = {s: {"sft_train": _counts([r for r in splits["sft_train"] if r["source"] == s], tokens),
                      "sft_val": _counts([r for r in splits["sft_val"] if r["source"] == s], tokens),
                      "rl_problems": _counts([r for r in splits["rl_train"] if r["source"] == s]),
                      "rl_held_back": _counts([r for r in splits["rl_held_back"] if r["source"] == s]),
                      "train_only_rows": sum(r["train_only"] is True for r in sft + rl if r["source"] == s)}
                  for s in sources}
    manifest = {
        "builder_version": BUILDER_VERSION, "dry_run": dry_run,
        "inputs": {"sft": [{"path": _rel(p), "sha256": sha256_bytes(p.read_bytes())} for p in sft_paths],
                   "rl": [{"path": _rel(p), "sha256": sha256_bytes(p.read_bytes())} for p in rl_paths],
                   "holdout_families": ({"path": _rel(holdout_path), "sha256": sha256_bytes(holdout_path.read_bytes()),
                                         "n": len(holdout)} if holdout_path else None),
                   "split_manifest": ({"path": _rel(split_manifest_path),
                                       "sha256": sha256_bytes(split_manifest_path.read_bytes()),
                                       "design_a_config": _rel(design_a_config_path)}
                                      if split_manifest_path else None)},
        "outputs": {name: {"sha256": sha256_bytes(b), "rows": len(files[name]), "bytes": len(b)}
                    for name, b in blobs.items()},
        "totals": {"sft_train": _counts(splits["sft_train"], tokens), "sft_val": _counts(splits["sft_val"], tokens),
                   "rl_problems": _counts(splits["rl_train"]), "rl_held_back": _counts(splits["rl_held_back"])},
        "per_source": per_source,
        "track_mix": {"sft_train": _mix(splits["sft_train"], "track"), "sft_val": _mix(splits["sft_val"], "track"),
                      "rl_problems": _mix(splits["rl_train"], "track")},
        "context_quality_mix": {"sft_train": _mix(splits["sft_train"], "context_quality"),
                                "rl_problems": _mix(splits["rl_train"], "context_quality")},
        "invariants": {"schema": True, "train_only_never_holdout": True, "whole_family_separation": True,
                       "heldout_dedup_clean": True, "detector_v2_no_unresolved": True,
                       "detector_v2_none": not (set(det_info.get("restrictions", {})) - {"none"}), "sft_prefix_exact": True,
                       "rl_marker_ready": True, "launcher_imports_bundled": True},
        "heldout_dedup": dedup_info, "detector_v2": det_info, "sft_tokenizer": screens.tokenizer_info,
        "launcher": launch, "sealed_split_or_lock_modified": False,
    }
    if routing is not None:
        manifest["design_a_routing"] = routing | {"sealed_entries_redacted_from_screen_info": redacted}
        manifest["invariants"]["sealed_absent_from_outputs"] = True
        leaks = sealed_leak_violations(
            blobs | {MANIFEST_NAME: json.dumps(manifest, sort_keys=True, ensure_ascii=False).encode("utf-8")}, sealed)
        if leaks:
            raise BuildError(leaks)
    if not dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, b in blobs.items():
            (out_dir / name).write_bytes(b)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=1, sort_keys=True, ensure_ascii=False) + "\n",
                                         encoding="utf-8")
    return manifest


def _rel(p: Path) -> str:
    rp = p.resolve()
    return str(rp.relative_to(ROOT)) if rp.is_relative_to(ROOT) else str(p)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sft", type=Path, action="append", default=[], help="SFT JSONL input (repeatable)")
    ap.add_argument("--rl", type=Path, action="append", default=[], help="RL JSONL input (repeatable)")
    ap.add_argument("--holdout-families", type=Path, default=None)
    ap.add_argument("--split-manifest", type=Path, default=None,
                    help="populated Design A manifest routing both views (replaces --holdout-families)")
    ap.add_argument("--design-a-config", type=Path, default=DESIGN_A_CONFIG)
    ap.add_argument("--reuse-checkpoint10-verdicts", action="store_true",
                    help="allow strictly matched reviewed false positives on kept checkpoint 10 pairs")
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--dry-run", action="store_true", help="validate and write only dataset_manifest.json")
    ap.add_argument("--launcher-check", action="store_true", help="only check the Colab launcher bundle")
    a = ap.parse_args()
    if a.launcher_check:
        rep = launcher_import_check()
        print(json.dumps(rep, indent=1))
        if not rep["ok"]:
            raise SystemExit(1)
        return
    if a.out_dir is None:
        ap.error("--out-dir is required")
    man = build(a.sft, a.rl, a.out_dir, holdout_path=a.holdout_families, dry_run=a.dry_run,
                reuse_checkpoint10_verdicts=a.reuse_checkpoint10_verdicts,
                split_manifest_path=a.split_manifest, design_a_config_path=a.design_a_config)
    print(json.dumps({k: man[k] for k in ("dry_run", "outputs", "totals", "track_mix")}, indent=1))


if __name__ == "__main__":
    main()
