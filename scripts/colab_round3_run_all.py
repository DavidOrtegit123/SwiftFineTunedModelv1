"""End-to-end Round 3 Colab A100 Orchestrator (Swift 6.4 + 80/20 Data + SFT v3 + Balanced GRPO v3).

Designed to run cleanly in a fresh Colab A100 (or L4) VM after mounting Google Drive
and unpacking the repo + `r3_deepseek_{sft,rl}.jsonl`.

Usage:
    python3 -u scripts/colab_round3_run_all.py \
        --deepseek-dir /content/r3_deepseek \
        --backup-dir /content/drive/MyDrive/SwiftFineTunedModelv1/round3
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[1]


def run_step(name: str, cmd: list[str], env: dict[str, str]) -> None:
    print(f"\n{'=' * 72}\n>>> START: {name}\n    CMD: {' '.join(cmd)}\n{'=' * 72}", flush=True)
    t0 = time.time()
    p = subprocess.Popen(cmd, cwd=str(REPO_DIR), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert p.stdout is not None
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    elapsed = (time.time() - t0) / 60.0
    if rc != 0:
        raise RuntimeError(f"Step '{name}' failed with exit code {rc} after {elapsed:.1f}m")
    print(f"\n>>> DONE: {name} ({elapsed:.1f}m)", flush=True)


def ensure_swift_installed(env: dict[str, str]) -> None:
    swiftly_bin = Path.home() / ".local/share/swiftly/bin"
    if (swiftly_bin / "swiftc").exists():
        env["PATH"] = f"{swiftly_bin}:{env.get('PATH', '')}"
    if shutil.which("swiftc", path=env["PATH"]):
        print("Swift already installed:", subprocess.check_output(["swift", "--version"], env=env, text=True).splitlines()[0], flush=True)
        return

    print("Installing Swift 6.4 via swiftly (~60s)...", flush=True)
    install_cmd = (
        "set -e; "
        "curl -L https://download.swift.org/swiftly/linux/swiftly-$(uname -m).tar.gz | tar -xz -C /tmp; "
        "/tmp/swiftly init --quiet-shell-followup --assume-yes --no-modify-profile; "
        "export PATH=$HOME/.local/share/swiftly/bin:$PATH; "
        "swiftly install --use 6.4.3 || swiftly install --use latest; "
        "swift --version"
    )
    run_step("Install Swift 6.4 via swiftly", ["bash", "-lc", install_cmd], env)
    env["PATH"] = f"{swiftly_bin}:{env.get('PATH', '')}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deepseek-dir", type=Path, default=Path("/content/r3_deepseek"))
    ap.add_argument("--data-dir", type=Path, default=Path("/content/swift_data_v3"))
    ap.add_argument("--backup-dir", type=Path, default=None)
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    ap.add_argument("--max-hf-keep", type=int, default=5000)
    ap.add_argument("--sft-epochs", type=int, default=3)
    ap.add_argument("--sft-lr", type=float, default=2e-5)
    ap.add_argument("--grpo-steps", type=int, default=100)
    ap.add_argument("--grpo-prompts-per-step", type=int, default=6)
    ap.add_argument("--grpo-group-size", type=int, default=8)
    ap.add_argument("--grpo-lr", type=float, default=1e-5)
    ap.add_argument("--grpo-kl-beta", type=float, default=0.02)
    ap.add_argument("--grpo-context-ratio", type=float, default=0.40)
    ap.add_argument("--skip-data", action="store_true")
    ap.add_argument("--skip-sft", action="store_true")
    ap.add_argument("--allow-t4", action="store_true")
    args = ap.parse_args()

    import torch

    assert torch.cuda.is_available(), "CUDA GPU is required!"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    bf16_ok = torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
    print(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM, bf16={bf16_ok})", flush=True)
    if not bf16_ok and not args.allow_t4:
        raise RuntimeError(
            f"Refusing to run on non-bf16 GPU '{gpu_name}'. Switch Colab runtime to A100 or L4 (or pass --allow-t4)."
        )

    env = os.environ.copy()
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    ensure_swift_installed(env)

    # Auto-detect Google Drive mount if --backup-dir wasn't passed explicitly
    backup_dir = args.backup_dir
    if backup_dir is None and Path("/content/drive/MyDrive").exists():
        backup_dir = Path("/content/drive/MyDrive/SwiftFineTunedModelv1/round3")
    if backup_dir:
        backup_dir.mkdir(parents=True, exist_ok=True)
        print(f"Drive backup enabled -> {backup_dir}", flush=True)
    else:
        print("[WARN] Google Drive not mounted; checkpoints will live only in /content/!", flush=True)

    # Auto-locate DeepSeek files from Drive if not in --deepseek-dir
    ds_dir = args.deepseek_dir
    if not (ds_dir / "r3_deepseek_sft.jsonl").exists() and backup_dir:
        alt = backup_dir / "r3_deepseek"
        if (alt / "r3_deepseek_sft.jsonl").exists():
            ds_dir = alt
    assert (ds_dir / "r3_deepseek_sft.jsonl").exists(), f"Missing r3_deepseek_sft.jsonl in {ds_dir}"
    assert (ds_dir / "r3_deepseek_rl.jsonl").exists(), f"Missing r3_deepseek_rl.jsonl in {ds_dir}"

    workers = min(12, max(4, os.cpu_count() or 4))
    is_a100 = vram_gb >= 35
    sft_micro = 4 if is_a100 else 2
    sft_accum = 8 if is_a100 else 16
    mbpp_batch = 32 if is_a100 else 16

    t_all = time.time()

    # 1. Stage 1: Build 80/20 Hybrid Round 3 Dataset
    if not args.skip_data:
        cmd_data = [
            sys.executable, "-u", "scripts/colab_round3_data.py",
            "--deepseek-dir", str(ds_dir),
            "--out-dir", str(args.data_dir),
            "--max-hf-keep", str(args.max_hf_keep),
            "--mbpp-batch", str(mbpp_batch),
            "--workers", str(workers),
        ]
        if backup_dir:
            cmd_data.extend(["--backup-dir", str(backup_dir / "swift_data_v3")])
        run_step("Round 3 80/20 Hybrid Data Assembly", cmd_data, env)

    # 2. Stage 2: Full bf16 SFT v3 + Benchmark Eval
    sft_ckpt_dir = Path("/content/checkpoints/sft_v3")
    if not args.skip_sft:
        cmd_sft = [
            sys.executable, "-u", "scripts/colab_phase2_sft.py",
            "--base-model", args.base_model,
            "--tag", "qwen2.5-coder-0.5b-sft-v3",
            "--thinking", "off",
            "--data-dir", str(args.data_dir),
            "--ckpt-dir", str(sft_ckpt_dir),
            "--results-dir", "/content/results",
            "--epochs", str(args.sft_epochs),
            "--lr", str(args.sft_lr),
            "--micro-batch", str(sft_micro),
            "--grad-accum", str(sft_accum),
            "--workers", str(workers),
        ]
        if backup_dir:
            cmd_sft.extend(["--backup-dir", str(backup_dir)])
        run_step("Round 3 Full bf16 SFT v3 + Eval", cmd_sft, env)

    sft_best = sft_ckpt_dir / "best"
    if not (sft_best / "config.json").exists():
        sft_best = sft_ckpt_dir / "final"
    assert (sft_best / "config.json").exists(), f"Missing SFT v3 checkpoint at {sft_best}"

    # 3. Stage 3: Balanced Stratified GRPO v3 (RLVR) + Benchmark Eval
    cmd_grpo = [
        sys.executable, "-u", "scripts/colab_phase3_grpo.py",
        "--sft-ckpt", str(sft_best),
        "--tag", "qwen2.5-coder-0.5b-sft-v3-grpo-v3",
        "--thinking", "off",
        "--rl-data", str(args.data_dir / "rl_problems.jsonl"),
        "--out-ckpt", "/content/checkpoints/grpo_v3",
        "--results-dir", "/content/results",
        "--steps", str(args.grpo_steps),
        "--prompts-per-step", str(args.grpo_prompts_per_step),
        "--group-size", str(args.grpo_group_size),
        "--lr", str(args.grpo_lr),
        "--kl-beta", str(args.grpo_kl_beta),
        "--ppo-epochs", "2",
        "--compile-reward", "0.15",
        "--context-ratio", str(args.grpo_context_ratio),
        "--workers", str(workers),
    ]
    if backup_dir:
        cmd_grpo.extend(["--backup-dir", str(backup_dir)])
    run_step("Round 3 Balanced Stratified GRPO v3 + Eval", cmd_grpo, env)

    print(f"\nALL ROUND 3 STAGES COMPLETE in {(time.time() - t_all) / 60.0:.1f}m!", flush=True)
    print("ROUND3_ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
