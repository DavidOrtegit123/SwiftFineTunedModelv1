"""Benchmark 3B-7B stock reference models on SwiftEval-25 & HumanEval-Swift in Colab.

Reuses the exact Phase 0 / Round 3 Swift 6.4.3 evaluation harness, prompts, and
sampling settings (`n=5, temp=0.2` for SwiftEval-25; `n=1, greedy` for
HumanEval-Swift) so every number is directly comparable with our 0.5B models
and upcoming 1.5B/3B scaled models.

Usage (inside Colab after unpacking repo + mounting Drive):
    python3 -u scripts/colab_ref_sweep.py \
        --backup-dir /content/drive/MyDrive/SwiftFineTunedModelv1/ref_3b_7b
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[1]

DEFAULT_MODEL_SPECS = [
    ("Qwen/Qwen2.5-Coder-3B-Instruct", "qwen2.5-coder-3b-ref", "off", 1024),
    ("Qwen/Qwen3-4B", "qwen3-4b-nothink-ref", "off", 1024),
    ("Qwen/Qwen2.5-Coder-7B-Instruct", "qwen2.5-coder-7b-ref", "off", 1024),
    ("codellama/CodeLlama-7b-Instruct-hf", "codellama-7b-ref", "off", 1024),
]

BENCH_SAMPLING = {
    ("swifteval", "off"):       {"n": 5, "temp": 0.2, "top_p": 0.95, "top_k": 0},
    ("swifteval", "on"):        {"n": 5, "temp": 0.6, "top_p": 0.95, "top_k": 20},
    ("humaneval_swift", "off"): {"n": 1, "temp": 0.0, "top_p": 1.0,  "top_k": 0},
    ("humaneval_swift", "on"):  {"n": 1, "temp": 0.6, "top_p": 0.95, "top_k": 20},
}

SEED = 42


def p55(text: str) -> None:
    """Print each line with 55-space left padding (avoids Colab left-side redaction box)."""
    pad = " " * 55
    for line in text.splitlines():
        print(f"{pad}{line}", flush=True)


def run_cmd(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print(f"$ {' '.join(cmd)}", flush=True)
    p = subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env)
    if p.returncode != 0:
        raise RuntimeError(f"Command failed ({p.returncode}): {' '.join(cmd)}")


def ensure_packages() -> None:
    try:
        import transformers
        parts = tuple(int(x) for x in transformers.__version__.split(".")[:2])
        if parts >= (4, 51):
            print(f"transformers {transformers.__version__} >= 4.51 (ok)", flush=True)
            return
    except Exception:
        pass
    print("Upgrading transformers>=4.51.0, accelerate, safetensors, huggingface_hub...", flush=True)
    run_cmd([
        sys.executable, "-m", "pip", "install", "-q", "-U",
        "transformers>=4.51.0", "accelerate", "safetensors", "huggingface_hub",
    ])


def ensure_swift(env: dict[str, str]) -> None:
    swiftly_bin = Path.home() / ".local/share/swiftly/bin"
    if (swiftly_bin / "swiftc").exists():
        env["PATH"] = f"{swiftly_bin}:{env.get('PATH', '')}"
    if shutil.which("swiftc", path=env["PATH"]):
        ver = subprocess.check_output(["swift", "--version"], env=env, text=True).splitlines()[0]
        print(f"Swift ready: {ver}", flush=True)
        return

    print("Installing Swift 6.4.3 via swiftly...", flush=True)
    install_cmd = (
        "set -e; "
        "curl -fsSL https://download.swift.org/swiftly/linux/swiftly-$(uname -m).tar.gz | tar -xz -C /tmp; "
        "/tmp/swiftly init --quiet-shell-followup --assume-yes --no-modify-profile; "
        "export PATH=$HOME/.local/share/swiftly/bin:$PATH; "
        "swiftly install --use 6.4.3 || swiftly install --use latest; "
        "swift --version"
    )
    run_cmd(["/bin/bash", "-lc", install_cmd], env=env)
    env["PATH"] = f"{swiftly_bin}:{env.get('PATH', '')}"


def prepare_prompts() -> dict[str, list[dict]]:
    he_path = REPO_DIR / "data/eval/humaneval_swift.jsonl"
    if not he_path.exists():
        run_cmd([sys.executable, "-m", "eval.fetch_humaneval_swift"], cwd=REPO_DIR)

    prompts_path = REPO_DIR / "data/eval/baseline_prompts.jsonl"
    if not prompts_path.exists():
        run_cmd([sys.executable, "-m", "eval.benchmarks", "export"], cwd=REPO_DIR)

    prompts_by_bench: dict[str, list[dict]] = {}
    with open(prompts_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                prompts_by_bench.setdefault(r["benchmark"], []).append(r)
    print("Prompts loaded:", {k: len(v) for k, v in prompts_by_bench.items()}, flush=True)
    return prompts_by_bench


def choose_batch_size(model_id: str, vram_gb: float) -> int:
    low = model_id.lower()
    is_7b = any(s in low for s in ("7b", "8b"))
    is_4b = "4b" in low
    if vram_gb >= 35:  # A100 40/80 GB
        return 16 if is_7b else 32
    if vram_gb >= 20:  # L4 22.5 GB
        if is_7b:
            return 6
        return 12 if is_4b else 16
    # T4 15 GB
    return 2 if is_7b else 6


def load_model(model_id: str, dtype):
    from transformers import AutoModelForCausalLM

    base_kwargs = {
        "attn_implementation": "sdpa",
        "device_map": "auto",
        "trust_remote_code": True,
    }
    last_err = None
    for dtype_key in ("dtype", "torch_dtype"):
        try:
            return AutoModelForCausalLM.from_pretrained(model_id, **{dtype_key: dtype}, **base_kwargs)
        except TypeError as e:
            last_err = e
            continue
    raise RuntimeError(f"Could not load {model_id}: {last_err}")


def render_prompt(tokenizer, system: str, user: str, thinking: str) -> str:
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    if getattr(tokenizer, "chat_template", None):
        kwargs = {"tokenize": False, "add_generation_prompt": True}
        try:
            return tokenizer.apply_chat_template(msgs, enable_thinking=(thinking == "on"), **kwargs)
        except TypeError:
            return tokenizer.apply_chat_template(msgs, **kwargs)
    # Fallback for older Llama-2 / CodeLlama tokenizers lacking chat_template
    return f"<s>[INST] <<SYS>>\n{system}\n<</SYS>>\n\n{user} [/INST]"


def decode_generation(tokenizer, gen_ids) -> str:
    raw = tokenizer.decode(gen_ids, skip_special_tokens=False)
    for tok in (
        tokenizer.eos_token,
        tokenizer.pad_token,
        "<|im_end|>",
        "<|endoftext|>",
        "<|im_start|>",
        "</s>",
        "<|eot_id|>",
    ):
        if tok:
            raw = raw.replace(tok, "")
    return raw.strip()


def sync_to_backup(src: Path, dst: Path | None) -> None:
    if dst is None or not src.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def generate_for_model(
    model_id: str,
    tag: str,
    thinking: str,
    max_new_tokens: int,
    prompts_by_bench: dict[str, list[dict]],
    out_path: Path,
    vram_gb: float,
    dtype,
) -> Path:
    import torch
    from transformers import AutoTokenizer

    expected = sum(len(prompts_by_bench[b]) * BENCH_SAMPLING[(b, thinking)]["n"] for b in prompts_by_bench)
    if out_path.exists():
        n_existing = sum(1 for l in open(out_path, encoding="utf-8") if l.strip())
        if n_existing == expected:
            print(f"[SKIP] {tag} already complete ({n_existing} rows)", flush=True)
            return out_path

    print(f"\n==================== Loading {model_id} ({tag}) ====================", flush=True)
    t_load = time.time()
    model = None
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = load_model(model_id, dtype)
        model.eval()
        print(f"Loaded {model_id} in {time.time() - t_load:.1f}s", flush=True)

        batch_size = choose_batch_size(model_id, vram_gb)
        sample_p = next(iter(prompts_by_bench.values()))[0]
        sample_rendered = render_prompt(tokenizer, sample_p["system"], sample_p["user"], thinking)
        print(f"[{tag}] batch={batch_size} | template tail: {sample_rendered[-90:]!r}", flush=True)

        out_rows = []
        for bench, prompts in prompts_by_bench.items():
            cfg = BENCH_SAMPLING[(bench, thinking)]
            n_samples, temp, top_p, top_k = cfg["n"], cfg["temp"], cfg["top_p"], cfg["top_k"]

            torch.manual_seed(SEED)
            torch.cuda.manual_seed_all(SEED)

            jobs = [
                (p["problem_id"], k, render_prompt(tokenizer, p["system"], p["user"], thinking))
                for p in prompts
                for k in range(n_samples)
            ]

            gen_kwargs = {
                "max_new_tokens": max_new_tokens,
                "do_sample": temp > 0,
                "pad_token_id": tokenizer.pad_token_id,
                "eos_token_id": tokenizer.eos_token_id,
            }
            if temp > 0:
                gen_kwargs["temperature"] = temp
                gen_kwargs["top_p"] = top_p
                if top_k > 0:
                    gen_kwargs["top_k"] = top_k

            t_bench = time.time()
            bench_rows = []
            idx_pos = 0
            cur_bs = batch_size
            while idx_pos < len(jobs):
                batch = jobs[idx_pos : idx_pos + cur_bs]
                try:
                    enc = tokenizer([j[2] for j in batch], return_tensors="pt", padding=True).to(model.device)
                    in_len = enc["input_ids"].shape[1]
                    with torch.no_grad():
                        out_ids = model.generate(**enc, **gen_kwargs)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if cur_bs == 1:
                        raise
                    cur_bs = max(1, cur_bs // 2)
                    print(f"  [OOM] Reducing batch size -> {cur_bs} for {tag}", flush=True)
                    continue

                for idx, (pid, k, _) in enumerate(batch):
                    gen_ids = out_ids[idx][in_len:]
                    text = decode_generation(tokenizer, gen_ids)
                    gen_tokens = int((gen_ids != tokenizer.pad_token_id).sum().item())
                    bench_rows.append({
                        "tag": tag,
                        "model_id": model_id,
                        "thinking": thinking,
                        "benchmark": bench,
                        "problem_id": pid,
                        "sample": k,
                        "text": text,
                        "gen_tokens": gen_tokens,
                        "temp": temp,
                        "top_p": top_p,
                        "top_k": top_k,
                        "max_new_tokens": max_new_tokens,
                        "seed": SEED,
                    })
                idx_pos += len(batch)
                if idx_pos >= len(jobs) or (idx_pos // max(1, cur_bs)) % 4 == 0:
                    print(f"  [{tag} | {bench}] {idx_pos}/{len(jobs)}", flush=True)

            secs = round(time.time() - t_bench, 2)
            for r in bench_rows:
                r["bench_gen_seconds"] = secs
            out_rows.extend(bench_rows)
            toks = sum(r["gen_tokens"] for r in bench_rows)
            print(
                f"  Done [{tag} | {bench}]: {len(bench_rows)} samples, "
                f"{toks / len(bench_rows):.0f} tok/sample, {toks / max(secs, 0.1):.0f} tok/s ({secs:.1f}s)",
                flush=True,
            )

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            for r in out_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Saved {len(out_rows)} rows -> {out_path}", flush=True)
        return out_path
    finally:
        if model is not None:
            del model
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("/content/ref_3b_7b/runs"))
    ap.add_argument("--results-dir", type=Path, default=Path("/content/ref_3b_7b/results"))
    ap.add_argument("--backup-dir", type=Path, default=None)
    ap.add_argument("--tags", nargs="*", default=None, help="Optional subset of tags to run")
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()

    ensure_packages()

    import torch
    import transformers

    assert torch.cuda.is_available(), "No CUDA GPU detected!"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    bf16_ok = torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16_ok else torch.float16
    p55(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) | bf16={bf16_ok} | transformers {transformers.__version__}")

    env = os.environ.copy()
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    ensure_swift(env)

    backup_dir = args.backup_dir
    if backup_dir is None and Path("/content/drive/MyDrive").exists():
        backup_dir = Path("/content/drive/MyDrive/SwiftFineTunedModelv1/ref_3b_7b")
    if backup_dir:
        (backup_dir / "runs").mkdir(parents=True, exist_ok=True)
        (backup_dir / "results").mkdir(parents=True, exist_ok=True)
        print(f"Drive backup enabled -> {backup_dir}", flush=True)

    prompts_by_bench = prepare_prompts()
    specs = DEFAULT_MODEL_SPECS
    if args.tags:
        wanted = set(args.tags)
        specs = [s for s in specs if s[1] in wanted]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.time()
    n_workers = args.workers or min(12, max(4, os.cpu_count() or 4))
    failed: list[tuple[str, str]] = []

    for model_id, tag, thinking, max_new_tokens in specs:
        run_path = args.out_dir / f"{tag}.jsonl"
        # Restore from Drive if resuming after a disconnect
        if not run_path.exists() and backup_dir and (backup_dir / "runs" / f"{tag}.jsonl").exists():
            shutil.copy2(backup_dir / "runs" / f"{tag}.jsonl", run_path)

        try:
            generate_for_model(
                model_id=model_id,
                tag=tag,
                thinking=thinking,
                max_new_tokens=max_new_tokens,
                prompts_by_bench=prompts_by_bench,
                out_path=run_path,
                vram_gb=vram_gb,
                dtype=dtype,
            )
            sync_to_backup(run_path, backup_dir / "runs" / f"{tag}.jsonl" if backup_dir else None)

            # Score immediately after each model so results are persisted incrementally
            run_cmd([
                sys.executable, "-u", "-m", "eval.score", str(run_path),
                "--backend", "colab",
                "--workers", str(n_workers),
                "--out-dir", str(args.results_dir),
                "--summary", str(args.results_dir / f"{tag}_summary.md"),
            ], cwd=REPO_DIR, env=env)

            scored_json = args.results_dir / f"{tag}.json"
            scored_md = args.results_dir / f"{tag}_summary.md"
            if backup_dir:
                sync_to_backup(scored_json, backup_dir / "results" / scored_json.name)
                sync_to_backup(scored_md, backup_dir / "results" / scored_md.name)

            if scored_json.exists():
                d = json.loads(scored_json.read_text(encoding="utf-8"))
                se = d["benchmarks"].get("swifteval", {})
                he = d["benchmarks"].get("humaneval_swift", {})
                p55(
                    f"[SCORED] {tag}: SE pass@1={se.get('pass_at_1', 0)*100:.1f}% "
                    f"pass@5={se.get('pass_at_5', 0)*100:.1f}% comp={se.get('compile_rate', 0)*100:.1f}% | "
                    f"HE pass@1={he.get('pass_at_1', 0)*100:.1f}% comp={he.get('compile_rate', 0)*100:.1f}% "
                    f"tok={he.get('mean_gen_tokens', 0):.0f}"
                )
        except Exception as e:
            print(f"[ERROR] {model_id} ({tag}): {e}", flush=True)
            traceback.print_exc()
            failed.append((tag, str(e)))

    # Final combined summary across all completed reference runs
    summary_md = args.results_dir / "ref_3b_7b_summary.md"
    run_cmd([
        sys.executable, "-u", "-m", "eval.score", str(args.out_dir),
        "--backend", "colab",
        "--workers", str(n_workers),
        "--out-dir", str(args.results_dir),
        "--summary", str(summary_md),
    ], cwd=REPO_DIR, env=env)
    if backup_dir:
        sync_to_backup(summary_md, backup_dir / "results" / summary_md.name)

    p55("================ REF 3B-7B SUMMARY ================")
    p55(summary_md.read_text(encoding="utf-8"))

    # Print compact per-model metrics JSON (55-space padded) for exact transcription
    compact = {}
    for _, tag, _, _ in specs:
        sj = args.results_dir / f"{tag}.json"
        if sj.exists():
            d = json.loads(sj.read_text(encoding="utf-8"))
            compact[tag] = {
                b: {
                    k: v for k, v in bd.items()
                    if k in ("pass_at_1", "pass_at_5", "compile_rate", "mean_gen_tokens", "n_problems", "n_samples", "error_buckets")
                }
                for b, bd in d.get("benchmarks", {}).items()
            }
    p55("COMPACT_METRICS_JSON=" + json.dumps(compact, separators=(",", ":")))

    # Bundle scored JSONs + summaries into a compact tarball and trigger Colab download if available
    import tarfile
    tar_path = args.results_dir.parent / "ref_3b_7b_results.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for p in sorted(args.results_dir.glob("*")):
            if p.is_file():
                tf.add(p, arcname=p.name)
    if backup_dir:
        sync_to_backup(tar_path, backup_dir / tar_path.name)
    p55(f"RESULTS_TAR={tar_path} ({tar_path.stat().st_size / 1024:.1f} KB)")

    if failed:
        p55(f"FAILED_MODELS: {failed}")
    p55(f"ALL_REF_3B_7B_DONE elapsed={(time.time() - t_all)/60:.1f}m")


if __name__ == "__main__":
    main()
