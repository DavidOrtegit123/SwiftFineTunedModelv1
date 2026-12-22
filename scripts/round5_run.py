"""Round 5 on one Colab GPU: SFT from stock, then compiler-reward GRPO, with the fixed fp32-master trainer.

Settings, data hashes, stop rules and the pass mark live in configs/round5_recipe.json. No public or private
benchmark runs here: the final checkpoint is backed up to Drive and scored once on the Mac in Docker. Run again with
the same paths after a disconnect: both trainers resume from their Drive state.

    python3 -u scripts/round5_run.py --data-dir round5_data --backup-dir /content/drive/MyDrive/<private run folder>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WORK = Path("/content/round5")
SFT_CKPT, GRPO_CKPT, RESULTS = WORK / "checkpoints/r5_sft", WORK / "checkpoints/r5_grpo", WORK / "results"
STEP_RE = re.compile(r"\[step (\d+)/(\d+)\] rew=\S+ compile=([\d.]+)% .* kl=(\S+) step_kl=\S+ epochs=\d+ "
                     r"loss=(\S+) \(([\d.]+)m\)")


def load_recipe(path: str = "configs/round5_recipe.json") -> dict:
    return json.loads((REPO / path).read_text(encoding="utf-8"))


def use_saved_sft(saved: Path) -> None:
    """RL-only run: copy a finished SFT model in as the starting point instead of training it again."""
    from scripts.train_state import is_complete, restore_from_backup
    final = SFT_CKPT / "final"
    restore_from_backup(final, saved)
    if not is_complete(final):
        raise SystemExit(f"no complete saved SFT model in {saved}")
    print(f"SFT model from {saved}, sha256={hashlib.sha256((final / 'model.safetensors').read_bytes()).hexdigest()}",
          flush=True)


def _flags(settings: dict) -> list[str]:
    return [x for k, v in settings.items() for x in (f"--{k}", str(v))]


def sft_command(recipe: dict, data: Path, backup: Path) -> list[str]:
    return [sys.executable, "-u", "scripts/colab_phase2_sft.py", "--base-model", recipe["base_model"],
            "--base-revision", recipe["base_revision"], "--data-dir", str(data), "--ckpt-dir", str(SFT_CKPT),
            "--results-dir", str(RESULTS), "--backup-dir", str(backup), "--skip-public-eval",
            *_flags(recipe["shared"]), *_flags(recipe["sft"])]


def grpo_command(recipe: dict, data: Path, backup: Path) -> list[str]:
    return [sys.executable, "-u", "scripts/colab_phase3_grpo.py", "--sft-ckpt", str(SFT_CKPT / "final"),
            "--rl-data", str(data / "rl_problems.jsonl"), "--out-ckpt", str(GRPO_CKPT),
            "--results-dir", str(RESULTS), "--backup-dir", str(backup), "--skip-public-eval",
            *_flags(recipe["shared"]), *_flags(recipe["grpo"])]


def check_data(recipe: dict, data: Path) -> None:
    for name, want in recipe["dataset"]["files"].items():
        p = data / name
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != want:
            raise SystemExit(f"{name} is missing or does not match the recipe")


class GrpoMonitor:
    """Reads the trainer's progress lines and returns a reason when a fixed stop rule is met."""

    def __init__(self, rules: dict, cap_minutes: float):
        self.r, self.cap = rules, cap_minutes
        self.compile: list[float] = []
        self.high_kl = 0

    def feed(self, line: str) -> str | None:
        m = STEP_RE.search(line)
        if m is None:
            return None
        step, total = int(m[1]), int(m[2])
        compile_rate, kl, loss, minutes = (float(m[i]) for i in (3, 4, 5, 6))
        if not (math.isfinite(kl) and math.isfinite(loss)):
            return f"nan or infinite loss/KL at step {step}"
        self.high_kl = self.high_kl + 1 if kl > self.r["max_reference_kl"] else 0
        if self.high_kl >= self.r["high_kl_logs_in_a_row"]:
            return f"kl above {self.r['max_reference_kl']} twice in a row at step {step}"
        self.compile.append(compile_rate)
        w = self.r["compile_window_logs"]
        if len(self.compile) >= 2 * w:
            first, last = sum(self.compile[:w]) / w, sum(self.compile[-w:]) / w
            if last < self.r["min_compile_ratio"] * first:
                return f"compile rate fell from {first:.0f}% to {last:.0f}% by step {step}"
        projected = minutes * total / step
        if step >= self.r["time_projection_from_step"] and projected > self.cap:
            return f"projected time {projected:.0f} min is over the {self.cap:.0f} min left"
        return None


def stream(cmd: list[str], *, cwd: Path, cap_minutes: float, monitor: GrpoMonitor | None = None) -> None:
    """Run a stage and echo its output. A stop rule, the time cap or a nonzero exit ends the run with SystemExit."""
    reason: list[str] = []
    p = subprocess.Popen(cmd, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         start_new_session=True)

    def stop(why: str) -> None:
        reason.append(why)
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    timer = threading.Timer(max(0.0, cap_minutes * 60), stop, args=("time cap reached",))
    timer.daemon = True
    timer.start()
    try:
        assert p.stdout is not None
        for line in p.stdout:
            print(line, end="", flush=True)
            why = monitor.feed(line) if monitor and not reason else None
            if why:
                stop(why)
        rc = p.wait()
    finally:
        timer.cancel()
        p.stdout.close()
    if reason:
        raise SystemExit(f"STOPPED: {reason[0]}. The last saved state is kept; there is no candidate to score.")
    if rc != 0:
        raise SystemExit(f"stage failed with exit code {rc}")


def cap_minutes(recipe: dict, requested: float | None) -> float:
    """The recipe's time cap, or a lower one so a dearer GPU stays inside the approved units."""
    limit = float(recipe["cap_minutes"])
    if requested is None:
        return limit
    if not 0 < requested <= limit:
        raise SystemExit(f"--cap-minutes must be above 0 and at most {limit:.0f}")
    return float(requested)


def check_swift(want: str) -> None:
    from scripts.colab_phase1_data import ensure_swift_on_path
    ensure_swift_on_path()
    got = subprocess.run(["swift", "--version"], capture_output=True, text=True, check=True).stdout
    if want not in got:
        raise SystemExit(f"Swift {want} required, found: {got.splitlines()[0] if got else 'nothing'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--backup-dir", type=Path, required=True)
    ap.add_argument("--cap-minutes", type=float, help="a lower time cap than the recipe's, for a dearer GPU")
    ap.add_argument("--recipe", default="configs/round5_recipe.json", help="recipe path inside the repository")
    ap.add_argument("--sft-from", type=Path, help="start RL from this finished SFT model and skip SFT")
    a = ap.parse_args()
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    recipe = load_recipe(a.recipe)
    data, cap, t0 = a.data_dir.resolve(), cap_minutes(recipe, a.cap_minutes), time.time()
    check_data(recipe, data)
    if not a.backup_dir.parent.is_dir():
        raise SystemExit(f"{a.backup_dir.parent} does not exist; mount Google Drive first")
    check_swift(recipe["swift_version"])

    def left() -> float:
        return cap - (time.time() - t0) / 60

    from scripts.train_state import is_complete
    if not is_complete(GRPO_CKPT):
        if a.sft_from:
            use_saved_sft(a.sft_from)
        else:
            stream(sft_command(recipe, data, a.backup_dir), cwd=REPO, cap_minutes=left())
        budget = left()
        stream(grpo_command(recipe, data, a.backup_dir), cwd=REPO, cap_minutes=budget,
               monitor=GrpoMonitor(recipe["stop_rules"], budget))
    digest = hashlib.sha256((GRPO_CKPT / "model.safetensors").read_bytes()).hexdigest()
    print(f"ROUND5_DONE candidate={recipe['evaluation']['candidate']} model.safetensors sha256={digest} "
          f"minutes={(time.time() - t0) / 60:.1f}", flush=True)


if __name__ == "__main__":
    main()
