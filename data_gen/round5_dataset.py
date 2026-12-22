"""Round 5 training set: the DeepSeek Round 3 rows plus the frozen Round 4 Design A export, for the fixed trainer.

Offline and $0. Inputs are hash-pinned. A Round 3 row flagged by either public-benchmark screen is dropped from both
views without adjudication (a false positive only costs a row). The Design A rows were cleared when that export was
frozen, so their pinned hashes stand in for the public screens. Every row of both sources is checked against the
frozen calibrated tier and the Design A dev rows, and one match stops the build. Only counts are printed.

    uv run --offline --no-sync --with torch --with transformers python -m data_gen.round5_dataset
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import zipfile
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
R3 = REPO / "data/synth/round3"
R4 = REPO / "data/synth/round4/design_a_private/dataset"
TIER = REPO / "data/synth/round4/cal_tier_private"
OUT = REPO / "data/synth/round5"
PINS = {
    R3 / "r3_deepseek_sft.jsonl": "9c83d4d412ddca382e61353aafbfe9a11fa4290c329fa676ca4bc25bfe3fb711",
    R3 / "r3_deepseek_rl.jsonl": "e6b21c61aeac9286cb7ebc0dc180b769ce410362feb63046cd04e6ef9d797603",
    R4 / "sft_train.jsonl": "5870af7837039b2d1022dfeb2b82f71d20258e9da567ff92e28410ded38a03f5",
    R4 / "rl_problems.jsonl": "884d6159fd2e9de4bbac48bd1e4510e999de10b18b74767f9ea4820ae56800c9",
    R4 / "sft_val.jsonl": "ee8eff8bc91f630c86d0fcd929973895633eb4bd144459aec0ffc4c8ae1a394b",
}
SWIFT_IMAGE = "swift@sha256:ba9cf5581a1e3995eea88826033863114e2dbca8c0e7f6af1988d7cbb3fdce40"
STABILITY = OUT / "stability.json"
# Everything the two trainers import. No benchmark file and no private test tier is ever bundled.
BUNDLE_CODE = (
    "configs/round5_recipe.json", "configs/round5_rl2_recipe.json", "data_gen/__init__.py", "data_gen/dedup.py", "eval/__init__.py",
    "eval/benchmarks.py", "eval/sandbox.py", "eval/score.py", "eval/xctest_shim.swift", "scripts/bf16_optim.py",
    "scripts/colab_phase1_data.py", "scripts/colab_phase2_sft.py", "scripts/colab_phase3_grpo.py",
    "scripts/colab_round2_data.py", "scripts/lora_utils.py", "scripts/round5_run.py", "scripts/train_state.py",
)
DATA_FILES = ("sft_train.jsonl", "sft_val.jsonl", "rl_problems.jsonl")


class Round5Error(RuntimeError):
    pass


def read_pinned(path: Path, sha256: str) -> list[dict]:
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise Round5Error(f"{path} does not match its pinned SHA-256")
    return [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]


def normalize_r3(sft: list[dict], rl: list[dict]) -> tuple[list[dict], list[dict]]:
    """Give the older rows the track, context and family fields the strict trainer and the screens need."""
    by_id = {r["id"]: r for r in rl}
    if len(by_id) != len(rl) or len({r["id"] for r in sft}) != len(sft) or set(by_id) != {r["id"] for r in sft}:
        raise Round5Error("SFT and RL views do not cover the same unique ids")
    out_s, out_r = [], []
    for s in sft:
        r = by_id[s["id"]]
        if (s["system"], s["user"]) != (r["system"], r["user"]):
            raise Round5Error(f"{s['id']}: SFT and RL prompts differ")
        shared = {"family_id": f"fam_{s['id']}", "train_only": True}
        out_s.append({**s, **shared, "track": r["track"], "context": r["context"], "tests": r["tests"]})
        out_r.append({**r, **shared})
    return out_s, out_r


def flagged_ids(violations: list[str]) -> set[str]:
    out = set()
    for v in violations:
        m = re.match(r"(?:sft|rl) (\S+): ", v)
        if m is None:
            raise Round5Error(f"unrecognised screen message: {v[:80]}")
        out.add(m.group(1))
    return out


def drop_ids(sft: list[dict], rl: list[dict], ids: set[str]) -> tuple[list[dict], list[dict]]:
    return [r for r in sft if r["id"] not in ids], [r for r in rl if r["id"] not in ids]


def stability_key(sft_row: dict, rl_row: dict) -> str:
    """Binds a stability result to the exact answer, context and tests that were run."""
    parts = [sft_row["assistant"], rl_row.get("context", ""), rl_row["tests"]]
    return hashlib.sha256(json.dumps(parts).encode("utf-8")).hexdigest()


def keep_stable(sft: list[dict], rl: list[dict], record: dict) -> tuple[list[dict], list[dict], int]:
    """Drop rows whose reference answer ever failed its own tests: they would reward the model at random."""
    answers, unstable = {r["id"]: r for r in sft}, set()
    for r in rl:
        got = record.get(r["id"])
        if got is None or got["sha256"] != stability_key(answers[r["id"]], r):
            raise Round5Error(f"{r['id']} has no matching stability result; run with --screen-stability first")
        if got["failures"]:
            unstable.add(r["id"])
    return (*drop_ids(sft, rl, unstable), len(unstable))


def measure_stability(sft: list[dict], rl: list[dict], runs: int = 30, workers: int = 6) -> dict:
    """Compile each reference answer once and run it `runs` times inside the no-network, read-only Swift container."""
    from concurrent.futures import ThreadPoolExecutor

    from eval.benchmarks import extract_code
    from eval.sandbox import CompilePool, cleanup_job
    from scripts.colab_phase3_grpo import FLAGS_SWIFT5, assemble_unit_test_swift, marker_passed, new_pass_marker

    answers = {r["id"]: r for r in sft}

    def one(r: dict) -> tuple[str, dict]:
        a, marker = answers[r["id"]], new_pass_marker()
        source = assemble_unit_test_swift(extract_code(a["assistant"]), r["tests"], context=r.get("context", ""),
                                          marker=marker)
        comp = pool.compile(source, flags=FLAGS_SWIFT5)
        ok = 0
        try:
            if comp.ok:
                name = pool._free.get()
                try:
                    loop = (f"i=0; while [ $i -lt {runs} ]; do timeout -s KILL 5 /jobs/{comp.job_dir.name}/a.out "
                            "</dev/null 2>/dev/null; echo; i=$((i+1)); done")
                    out = subprocess.run(["docker", "exec", "-e", "SWIFT_BACKTRACE=enable=no", name, "sh", "-c", loop],
                                         capture_output=True, text=True, timeout=runs * 6 + 30).stdout
                finally:
                    pool._free.put(name)
                ok = sum(marker_passed(line, marker) for line in out.splitlines())
        finally:
            cleanup_job(comp.job_dir)
        return r["id"], {"sha256": stability_key(a, r), "failures": runs - ok}

    with CompilePool(image=SWIFT_IMAGE, workers=workers) as pool, ThreadPoolExecutor(workers) as ex:
        return dict(ex.map(one, rl))


def check_provenance(sft: list[dict]) -> None:
    """Every training answer comes from a DeepSeek model or the MIT-licensed Exercism track."""
    for r in sft:
        if r["source"] == "exercism_swift":
            continue
        teacher = str(r.get("teacher") or r.get("model") or "")
        if "deepseek" not in r["source"] or not teacher.startswith("deepseek-"):
            raise Round5Error(f"{r['id']}: source {r['source']!r}, teacher {teacher!r} is not allowed")


def private_test_matches(rows: list[dict], val: list[dict]) -> dict[str, int]:
    """Matching training rows per private set, as counts only (the sealed half is never itemized)."""
    from data_gen.dedup import CorpusDedupIndex, fingerprint_record
    from data_gen.round4_tier_v3_screen import frozen_tier_families
    from eval.round4_tier_eval import _load_config, load_frozen_tier_manifest

    index = CorpusDedupIndex()
    families = frozen_tier_families(load_frozen_tier_manifest(_load_config()), [TIER / "full_1", TIER / "full_1_cont"])
    for fam in families.values():
        for view in ("sft", "rl"):
            index.add_record(fam[view], label=fam["split"])
    for r in val:
        index.add_record(r, label="design_a_dev")
    hits: Counter = Counter({"dev_cal": 0, "sealed_cal": 0, "design_a_dev": 0})
    for r in rows:
        fp = fingerprint_record(r, label="train", prompt_ngram_n=index.prompt_ngram_n, code_ngram_n=index.code_ngram_n)
        hits.update({index.entries[i].label for i, _ in index.find_matches(fp)})
    return dict(hits)


def build(out: Path = OUT, screen_stability: bool = False) -> dict:
    from data_gen import round4_dataset_builder as B

    r3_s, r3_r, r4_s, r4_r, val = (read_pinned(p, h) for p, h in PINS.items())
    r3_s, r3_r = normalize_r3(r3_s, r3_r)
    held = flagged_ids(B.heldout_dedup_violations(r3_s, r3_r)[0])
    detector = flagged_ids(B.detector_v2_violations(r3_s, r3_r)[0])
    r3_s, r3_r = drop_ids(r3_s, r3_r, held | detector)
    sft = sorted(r3_s + r4_s, key=lambda r: r["id"])
    rl = sorted(r3_r + r4_r, key=lambda r: r["id"])
    check_provenance(sft)
    if screen_stability:
        STABILITY.parent.mkdir(parents=True, exist_ok=True)
        STABILITY.write_text(json.dumps(measure_stability(sft, rl), indent=0), encoding="utf-8")
    if not STABILITY.exists():
        raise Round5Error("no stability results; run with --screen-stability first")
    sft, rl, unstable = keep_stable(sft, rl, json.loads(STABILITY.read_text(encoding="utf-8")))
    private = private_test_matches(sft + rl, val)
    screen, tok_info = B.real_sft_prefix()
    prefix, tokens = screen(sft)
    problems = B.check_schema(sft, rl) + prefix + B.rl_marker_violations(rl)
    if {r["id"] for r in sft} != {r["id"] for r in rl}:
        problems.append("SFT and RL views cover different ids")
    if any(private.values()):
        problems.append(f"training rows match private test sets: {private}")
    if problems:
        raise Round5Error("; ".join(problems[:5]))

    data = out / "dataset"
    data.mkdir(parents=True, exist_ok=True, mode=0o700)
    files = {}
    for name, rows in zip(DATA_FILES, (sft, val, rl)):
        blob = B.jsonl_bytes(rows)
        (data / name).write_bytes(blob)
        os.chmod(data / name, 0o600)
        files[name] = {"rows": len(rows), "sha256": hashlib.sha256(blob).hexdigest()}
    manifest = {
        "schema_version": "round5.dataset.v1", "files": files, "tokenizer": tok_info,
        "round3_rows_dropped": {"heldout_dedup": len(held), "detector_v2": len(detector), "total": len(held | detector)},
        "unstable_rows_dropped": unstable,
        "private_test_matches": private,
        "sources": dict(Counter("exercism" if r["source"] == "exercism_swift" else "deepseek" for r in sft)),
        "tracks": dict(Counter(r["track"] for r in sft)),
        "rl_with_context": sum(bool(r.get("context", "").strip()) for r in rl),
        "sft_total_tokens": sum(t["total_tokens"] for t in tokens.values()),
        "sft_supervised_tokens": sum(t["supervised_tokens"] for t in tokens.values()),
    }
    (data / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    return manifest


def write_bundle(data: Path, out: Path) -> str:
    """Zip the trainer code and the three data files for Colab. Returns the archive's SHA-256."""
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for rel in BUNDLE_CODE:
            z.write(REPO / rel, rel)
        for name in DATA_FILES:
            z.write(Path(data) / name, f"round5_data/{name}")
    os.chmod(out, 0o600)
    return hashlib.sha256(Path(out).read_bytes()).hexdigest()


NOTEBOOK_CELLS = (
    ("markdown", "# Round 5 · fixed-trainer SFT and GRPO (private)\n\nUse an **A100**, or an **L4** if none is available, and set `CAP_MINUTES` for its rate. Put `round5_bundle.zip` in "
                 "`MyDrive/SwiftFineTunedModelv1/round5/` first. After a disconnect, run all cells again to resume."),
    ("code", """from google.colab import drive
drive.mount('/content/drive')
import hashlib, pathlib, shutil, zipfile
RUN = pathlib.Path('/content/drive/MyDrive/SwiftFineTunedModelv1/round5')
free_gb = shutil.disk_usage('/content/drive').free / 1e9
assert free_gb > 45, f'only {free_gb:.0f} GB free on Drive'
blob = (RUN / 'round5_bundle.zip').read_bytes()
assert hashlib.sha256(blob).hexdigest() == '@SHA@', 'wrong bundle'
zipfile.ZipFile(RUN / 'round5_bundle.zip').extractall('/content/round5_repo')
print('bundle ok,', round(free_gb), 'GB free')
"""),
    ("code", """import subprocess
subprocess.run(['bash', '-lc', '''set -e
export PATH=$HOME/.local/share/swiftly/bin:$PATH
if ! command -v swiftc >/dev/null; then
  curl -fsSL https://download.swift.org/swiftly/linux/swiftly-$(uname -m).tar.gz | tar -xz -C /tmp
  /tmp/swiftly init --quiet-shell-followup --assume-yes --no-modify-profile
  swiftly install --use 6.4.3 || true  # can exit 1 after a good install; the runner checks the version
fi
swift --version; nvidia-smi --query-gpu=name,memory.total --format=csv'''], check=True)
"""),
    ("code", """import subprocess, sys
CAP_MINUTES = 130  # keep this at or below 16.4 units / the displayed units per hour * 60, and at most 360
p = subprocess.Popen([sys.executable, '-u', 'scripts/round5_run.py', '--data-dir', 'round5_data',
                      '--backup-dir', str(RUN), '--cap-minutes', str(CAP_MINUTES)], cwd='/content/round5_repo', stdout=subprocess.PIPE,
                     stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    print(line, end='', flush=True)
print('exit code', p.wait())
"""),
    ("code", """# Always run this last: finish the Drive copy, then release the GPU so it stops using compute units.
from google.colab import drive, runtime
drive.flush_and_unmount()
print('FLUSHED AND UNMOUNTED')
runtime.unassign()
"""),
)


def write_notebook(bundle_sha256: str, out: Path) -> None:
    cells = []
    for kind, text in NOTEBOOK_CELLS:
        cell = {"cell_type": kind, "metadata": {}, "source": text.replace("@SHA@", bundle_sha256).splitlines(True)}
        cells.append(cell if kind == "markdown" else {**cell, "outputs": [], "execution_count": None})
    nb = {"nbformat": 4, "nbformat_minor": 4, "cells": cells,
          "metadata": {"accelerator": "GPU", "colab": {"gpuType": "A100"},
                       "kernelspec": {"name": "python3", "display_name": "Python 3"}}}
    Path(out).write_text(json.dumps(nb, indent=1), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bundle", action="store_true", help="also write the Colab bundle and notebook (needs configs/round5_recipe.json)")
    ap.add_argument("--screen-stability", action="store_true", help="rerun every reference answer in Docker (minutes)")
    a = ap.parse_args()
    print(json.dumps(build(screen_stability=a.screen_stability), indent=1))
    if a.bundle:
        recipe = json.loads((REPO / "configs/round5_recipe.json").read_text(encoding="utf-8"))
        for name, want in recipe["dataset"]["files"].items():
            if hashlib.sha256((OUT / "dataset" / name).read_bytes()).hexdigest() != want:
                raise Round5Error(f"{name} does not match the recipe")
        sha = write_bundle(OUT / "dataset", OUT / "round5_bundle.zip")
        write_notebook(sha, OUT / "round5_colab.ipynb")
        print("bundle sha256", sha)


if __name__ == "__main__":
    main()
