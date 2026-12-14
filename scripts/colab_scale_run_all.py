"""End-to-end Scaling Orchestrator for 1.5B / 3B SwiftCoder-RLVR on Colab A100/L4.

Reuses the proven Round 3 dataset (`swift_data_v3` on Google Drive, $0 extra API cost!):
  1. Ensures transformers>=4.51 and Swift 6.4.3 via swiftly.
  2. Full SFT (resumes automatically if `backup_dir/checkpoints/sft/best` exists).
  3. 40/60 Stratified Compiler-in-the-Loop GRPO (with CPU-offloaded ref_model for VRAM safety).
  4. Automatic Same-Basin Model Soup sweep (`alpha in {0.20, 0.30, 0.35, 0.50}`) + Drive backup.

`--precision` (default auto: fp32 master weights when they fit, else Kahan bf16 AdamW) is passed to SFT and GRPO,
along with the GRPO controls (`--grpo-kl-guard-mode`, `--grpo-loss-agg`, ...); see scripts/bf16_optim.py and
scripts/colab_phase3_grpo.py. v3 reproduction: `--precision bf16_pure --sft-loss-weighting micro_batch
--grpo-kl-guard-mode ref`.

Usage:
    python3 -u scripts/colab_scale_run_all.py --size 1.5b
    python3 -u scripts/colab_scale_run_all.py --size 3b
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
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from scripts.train_state import resolve_checkpoint_dir

PRESETS = {
    "1.5b": {
        "base_model": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
        "tag_base": "swiftcoder-1.5b",
        "sft_lr": 1.5e-5,
        "sft_lr_lora": 1.0e-4,
        "grpo_lr": 8e-6,
        "grpo_lr_lora": 4e-5,
        "backup_subdir": "scale_1.5b",
    },
    "3b": {
        "base_model": "Qwen/Qwen2.5-Coder-3B-Instruct",
        "tag_base": "swiftcoder-3b",
        "sft_lr": 1.0e-5,
        "sft_lr_lora": 8e-5,
        "grpo_lr": 5e-6,
        "grpo_lr_lora": 3e-5,
        "backup_subdir": "scale_3b",
    },
}


def p55(text: str) -> None:
    pad = " " * 55
    for line in text.splitlines():
        print(f"{pad}{line}", flush=True)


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


def ensure_packages() -> None:
    try:
        import transformers
        parts = tuple(int(x) for x in transformers.__version__.split(".")[:2])
        if parts >= (4, 51):
            print(f"transformers {transformers.__version__} >= 4.51 (ok)", flush=True)
            return
    except Exception:
        pass
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.51.0", "accelerate", "safetensors", "huggingface_hub"],
        check=True,
    )


def ensure_swift_installed(env: dict[str, str]) -> None:
    swiftly_bin = Path.home() / ".local/share/swiftly/bin"
    if (swiftly_bin / "swiftc").exists():
        env["PATH"] = f"{swiftly_bin}:{env.get('PATH', '')}"
    if shutil.which("swiftc", path=env["PATH"]):
        print("Swift already installed:", subprocess.check_output(["swift", "--version"], env=env, text=True).splitlines()[0], flush=True)
        return

    install_cmd = (
        "set -e; "
        "curl -fsSL https://download.swift.org/swiftly/linux/swiftly-$(uname -m).tar.gz | tar -xz -C /tmp; "
        "/tmp/swiftly init --quiet-shell-followup --assume-yes --no-modify-profile; "
        "export PATH=$HOME/.local/share/swiftly/bin:$PATH; "
        "swiftly install --use 6.4.3 || swiftly install --use latest; "
        "swift --version"
    )
    run_step("Install Swift 6.4.3 via swiftly", ["bash", "-lc", install_cmd], env)
    env["PATH"] = f"{swiftly_bin}:{env.get('PATH', '')}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", choices=["1.5b", "3b"], default="1.5b")
    ap.add_argument("--base-model", default=None)
    ap.add_argument("--data-dir", type=Path, default=None, help="Path to swift_data_v3 (auto-detected on Drive if omitted).")
    ap.add_argument("--backup-dir", type=Path, default=None)
    ap.add_argument("--sft-epochs", type=int, default=3)
    ap.add_argument("--sft-lr", type=float, default=None)
    ap.add_argument("--sft-loss-weighting", choices=["token", "micro_batch"], default="token")
    ap.add_argument("--resume", choices=["auto", "never", "require"], default="auto")
    ap.add_argument("--grpo-steps", type=int, default=100)
    ap.add_argument("--grpo-prompts-per-step", type=int, default=5)
    ap.add_argument("--grpo-group-size", type=int, default=8)
    ap.add_argument("--grpo-lr", type=float, default=None)
    ap.add_argument("--grpo-warmup-steps", type=int, default=3)
    ap.add_argument("--grpo-max-kl", type=float, default=0.15)
    ap.add_argument("--grpo-kl-beta", type=float, default=0.02)
    ap.add_argument("--grpo-context-ratio", type=float, default=0.40)
    ap.add_argument("--lora", choices=["auto", "always", "never"], default="auto", help="LoRA mode: 'auto' uses high-rank bf16 LoRA for 3B on <35 GB GPUs (L4) and full bf16 on A100.")
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lora-alpha", type=float, default=128.0)
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.20, 0.30, 0.35, 0.50])
    ap.add_argument("--precision", choices=["auto", "fp32_master_bf16", "bf16_kahan", "bf16_pure"], default="auto",
                    help="Training precision for SFT and GRPO (LoRA: auto or bf16_pure).")
    ap.add_argument("--save-fp32-weights", choices=["auto", "always", "never"], default="auto")
    ap.add_argument("--soup-fp32-parents", choices=["auto", "never"], default="auto")
    ap.add_argument("--grpo-kl-guard-mode", choices=["old_policy", "ref"], default="old_policy")
    ap.add_argument("--grpo-logprob-temp", choices=["unit", "sampling"], default="unit")
    ap.add_argument("--grpo-loss-agg", choices=["sequence", "token"], default="sequence")
    ap.add_argument("--grpo-clip-eps-high", type=float, default=None)
    ap.add_argument("--grpo-advantage-norm", choices=["std", "mean_only"], default="std")
    ap.add_argument("--grpo-max-zero-var-retries", type=int, default=0)
    ap.add_argument("--skip-sft", action="store_true")
    ap.add_argument("--skip-grpo", action="store_true")
    args = ap.parse_args()

    ensure_packages()

    import torch

    assert torch.cuda.is_available(), "CUDA GPU is required!"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    bf16_ok = torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
    p55(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM, bf16={bf16_ok}) | target={args.size}")
    if not bf16_ok:
        raise RuntimeError(f"Refusing to train on non-bf16 GPU '{gpu_name}'. Switch to A100 or L4.")
    use_lora = (args.lora == "always") or (args.lora == "auto" and args.size == "3b" and vram_gb < 35)
    if args.size == "3b" and vram_gb < 35 and not use_lora:
        raise RuntimeError(f"Full bf16 3B SFT+GRPO requires A100 (40/80 GB), got {gpu_name} ({vram_gb:.1f} GB). Use --lora auto.")
    if use_lora and args.precision not in ("auto", "bf16_pure"):
        raise RuntimeError(f"--precision {args.precision} does not apply to LoRA (fp32 adapters on a bf16 base).")

    preset = PRESETS[args.size]
    base_model = args.base_model or preset["base_model"]
    tag_base = preset["tag_base"]
    sft_lr = args.sft_lr or (preset["sft_lr_lora"] if use_lora else preset["sft_lr"])
    grpo_lr = args.grpo_lr or (preset["grpo_lr_lora"] if use_lora else preset["grpo_lr"])
    p55(
        f"MODE: {'LoRA r=' + str(args.lora_r) + '/a=' + str(int(args.lora_alpha)) if use_lora else 'full'} | "
        f"precision={args.precision} | "
        f"sft_lr={sft_lr:.1e} | grpo_lr={grpo_lr:.1e} | warmup={args.grpo_warmup_steps} | max_kl={args.grpo_max_kl}"
    )

    env = os.environ.copy()
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    ensure_swift_installed(env)

    drive_root = Path("/content/drive/MyDrive/SwiftFineTunedModelv1")
    backup_dir = args.backup_dir or (drive_root / preset["backup_subdir"] if drive_root.parent.exists() else None)
    if backup_dir:
        backup_dir.mkdir(parents=True, exist_ok=True)
        free_gb = shutil.disk_usage(backup_dir).free / (1024 ** 3)
        print(f"Drive backup enabled -> {backup_dir} ({free_gb:.1f} GB free)", flush=True)
        if args.size == "3b" and free_gb < 20.0:
            print(f"[WARN] Drive has {free_gb:.1f} GB free; 3B checkpoints are ~6.2 GB each!", flush=True)
    else:
        print("[WARN] Google Drive not mounted! Mount Drive first so swift_data_v3 & checkpoints are accessible.", flush=True)

    # Locate swift_data_v3 (prefer local copy for fast I/O, copy from Drive if needed)
    data_dir = args.data_dir or Path("/content/swift_data_v3")
    drive_data = drive_root / "round3" / "swift_data_v3"
    if not (data_dir / "sft_train.jsonl").exists() and (drive_data / "sft_train.jsonl").exists():
        print(f"Copying swift_data_v3 from Drive ({drive_data}) -> {data_dir}...", flush=True)
        shutil.copytree(drive_data, data_dir, dirs_exist_ok=True)
    assert (data_dir / "sft_train.jsonl").exists(), f"Missing sft_train.jsonl in {data_dir} (or {drive_data})!"
    assert (data_dir / "rl_problems.jsonl").exists(), f"Missing rl_problems.jsonl in {data_dir}!"

    workers = min(12, max(4, os.cpu_count() or 4))
    is_a100 = vram_gb >= 35
    if args.size == "3b":
        sft_micro, sft_accum = (2, 16)
    else:
        sft_micro, sft_accum = (4, 8) if is_a100 else (2, 16)

    work_dir = Path(f"/content/{preset['backup_subdir']}")
    results_dir = work_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    sft_ckpt_dir = work_dir / "checkpoints" / "sft"
    sft_best = sft_ckpt_dir / "best"
    grpo_ckpt = work_dir / "checkpoints" / "grpo"
    soup_best = work_dir / "checkpoints" / "soup_best"

    # Resume check from Drive (supports atomic COMPLETE.json / .old and legacy v3 checkpoints)
    if args.resume != "never" and backup_dir and resolve_checkpoint_dir(sft_best) is None:
        drive_sft = resolve_checkpoint_dir(backup_dir / "checkpoints" / "sft" / "best")
        if drive_sft is not None:
            print(f"[RESUME] Restoring SFT checkpoint from {drive_sft}...", flush=True)
            shutil.copytree(drive_sft, sft_best, dirs_exist_ok=True)
    if args.resume != "never" and backup_dir and resolve_checkpoint_dir(grpo_ckpt) is None:
        drive_grpo = resolve_checkpoint_dir(backup_dir / "checkpoints" / "grpo")
        if drive_grpo is not None:
            print(f"[RESUME] Restoring GRPO checkpoint from {drive_grpo}...", flush=True)
            shutil.copytree(drive_grpo, grpo_ckpt, dirs_exist_ok=True)
    if backup_dir and (backup_dir / "results").exists():
        for f in (backup_dir / "results").glob("*"):
            if f.is_file() and not (results_dir / f.name).exists():
                shutil.copy2(f, results_dir / f.name)

    t_all = time.time()

    # 1. Stage 1: Full bf16 or LoRA SFT (skip only when both checkpoint and eval results exist, so mid-run Drive
    #    backups of epoch-N `best` still resume through remaining epochs via colab_phase2_sft.py --resume auto).
    sft_done = resolve_checkpoint_dir(sft_best) is not None and (results_dir / f"{tag_base}-sft.json").exists()
    if not args.skip_sft and (args.resume == "never" or not sft_done):
        cmd_sft = [
            sys.executable, "-u", "scripts/colab_phase2_sft.py",
            "--base-model", base_model,
            "--tag", f"{tag_base}-sft",
            "--thinking", "off",
            "--data-dir", str(data_dir),
            "--ckpt-dir", str(sft_ckpt_dir),
            "--results-dir", str(results_dir),
            "--epochs", str(args.sft_epochs),
            "--lr", str(sft_lr),
            "--micro-batch", str(sft_micro),
            "--grad-accum", str(sft_accum),
            "--loss-weighting", args.sft_loss_weighting,
            "--precision", args.precision,
            "--save-fp32-weights", args.save_fp32_weights,
            "--resume", args.resume,
            "--workers", str(workers),
        ]
        if use_lora:
            cmd_sft.extend(["--lora", "--lora-r", str(args.lora_r), "--lora-alpha", str(args.lora_alpha)])
        if backup_dir:
            cmd_sft.extend(["--backup-dir", str(backup_dir)])
        run_step(f"{tag_base} {'LoRA' if use_lora else 'Full'} SFT + Eval", cmd_sft, env)
    else:
        print(f"[SKIP] SFT already exists at {resolve_checkpoint_dir(sft_best) or sft_best}", flush=True)

    resolved_sft = resolve_checkpoint_dir(sft_best) or resolve_checkpoint_dir(sft_ckpt_dir / "final")
    assert resolved_sft is not None, f"Missing SFT checkpoint at {sft_best}"
    sft_best = resolved_sft

    # 2. Stage 2: 40/60 Stratified GRPO (RLVR)
    grpo_done = resolve_checkpoint_dir(grpo_ckpt) is not None and (results_dir / f"{tag_base}-grpo.json").exists()
    if not args.skip_grpo and (args.resume == "never" or not grpo_done):
        cmd_grpo = [
            sys.executable, "-u", "scripts/colab_phase3_grpo.py",
            "--sft-ckpt", str(sft_best),
            "--tag", f"{tag_base}-grpo",
            "--thinking", "off",
            "--rl-data", str(data_dir / "rl_problems.jsonl"),
            "--out-ckpt", str(grpo_ckpt),
            "--results-dir", str(results_dir),
            "--steps", str(args.grpo_steps),
            "--prompts-per-step", str(args.grpo_prompts_per_step),
            "--group-size", str(args.grpo_group_size),
            "--lr", str(grpo_lr),
            "--warmup-steps", str(args.grpo_warmup_steps),
            "--max-kl", str(args.grpo_max_kl),
            "--kl-beta", str(args.grpo_kl_beta),
            "--ppo-epochs", "2",
            "--compile-reward", "0.15",
            "--context-ratio", str(args.grpo_context_ratio),
            "--offload-ref", "auto",
            "--precision", args.precision,
            "--save-fp32-weights", args.save_fp32_weights,
            "--kl-guard-mode", args.grpo_kl_guard_mode,
            "--logprob-temp", args.grpo_logprob_temp,
            "--loss-agg", args.grpo_loss_agg,
            "--advantage-norm", args.grpo_advantage_norm,
            "--max-zero-var-retries", str(args.grpo_max_zero_var_retries),
            "--resume", args.resume,
            "--workers", str(workers),
        ]
        if args.grpo_clip_eps_high is not None:
            cmd_grpo.extend(["--clip-eps-high", str(args.grpo_clip_eps_high)])
        if use_lora:
            cmd_grpo.extend(["--lora", "--lora-r", str(args.lora_r), "--lora-alpha", str(args.lora_alpha)])
        if backup_dir:
            cmd_grpo.extend(["--backup-dir", str(backup_dir)])
        run_step(f"{tag_base} {'LoRA ' if use_lora else ''}40/60 Stratified GRPO + Eval", cmd_grpo, env)
    else:
        print(f"[SKIP] GRPO already exists at {resolve_checkpoint_dir(grpo_ckpt) or grpo_ckpt}", flush=True)

    resolved_grpo = resolve_checkpoint_dir(grpo_ckpt)
    assert resolved_grpo is not None, f"Missing GRPO checkpoint at {grpo_ckpt}"
    grpo_ckpt = resolved_grpo

    # 3. Stage 3: Same-Basin Model Soup Sweep
    cmd_soup = [
        sys.executable, "-u", "scripts/colab_soup_sweep.py",
        "--sft-ckpt", str(sft_best),
        "--grpo-ckpt", str(grpo_ckpt),
        "--tag-prefix", f"{tag_base}-soup",
        "--alphas", *[str(a) for a in args.alphas],
        "--thinking", "off",
        "--out-best-ckpt", str(soup_best),
        "--fp32-parents", args.soup_fp32_parents,
        "--results-dir", str(results_dir),
        "--workers", str(workers),
    ]
    if backup_dir:
        cmd_soup.extend(["--backup-dir", str(backup_dir)])
    run_step(f"{tag_base} Model Soup Sweep", cmd_soup, env)

    p55(f"ALL_SCALE_DONE size={args.size} elapsed={(time.time() - t_all) / 60.0:.1f}m")


if __name__ == "__main__":
    main()
