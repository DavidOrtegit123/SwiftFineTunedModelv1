"""End-to-end Phase 0 baseline sweep + Swift 6.4 scoring runner for Google Colab.

Runs inside a disposable Google Colab GPU VM:
1. Verifies CUDA GPU & installs/upgrades transformers + accelerate.
2. Fetches public MultiPL-E humaneval-swift and exports baseline_prompts.jsonl.
3. Runs batched generation across all 7 queued baseline configs.
4. Installs Swift 6.4 (via swiftly) and runs `eval.score --backend colab`.
5. Prints baseline_summary.md, a base64 tarball of results/, and triggers Colab download.
"""

from __future__ import annotations

import base64
import gc
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import traceback
from pathlib import Path

REPO_DIR = Path("/content/SwiftFineTunedModelv1")
OUT_DIR = Path("/content/baseline_runs")
RESULTS_DIR = Path("/content/results")

MODEL_SPECS = [
    # Sub-1B candidates
    ("Qwen/Qwen2.5-Coder-0.5B-Instruct", "qwen2.5-coder-0.5b", "off", 1024),
    ("Qwen/Qwen3-0.6B", "qwen3-0.6b-nothink", "off", 1024),
    ("Qwen/Qwen3-0.6B", "qwen3-0.6b-think", "on", 2048),
    ("Qwen/Qwen3.5-0.8B", "qwen3.5-0.8b-nothink", "off", 1024),
    ("Qwen/Qwen3.5-0.8B", "qwen3.5-0.8b-think", "on", 2048),
    # Target-to-beat larger base references
    ("Qwen/Qwen2.5-Coder-1.5B-Instruct", "qwen2.5-coder-1.5b-ref", "off", 1024),
    ("Qwen/Qwen3-1.7B", "qwen3-1.7b-nothink-ref", "off", 1024),
]

BENCH_SAMPLING = {
    ("swifteval", "off"):       {"n": 5, "temp": 0.2, "top_p": 0.95, "top_k": 0},
    ("swifteval", "on"):        {"n": 5, "temp": 0.6, "top_p": 0.95, "top_k": 20},
    ("humaneval_swift", "off"): {"n": 1, "temp": 0.0, "top_p": 1.0,  "top_k": 0},
    ("humaneval_swift", "on"):  {"n": 1, "temp": 0.6, "top_p": 0.95, "top_k": 20},
}

SEED = 42


def run_cmd(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"$ {' '.join(cmd)}", flush=True)
    p = subprocess.run(cmd, cwd=str(cwd) if cwd else None)
    if p.returncode != 0:
        raise RuntimeError(f"Command failed ({p.returncode}): {' '.join(cmd)}")


def ensure_packages() -> None:
    print("Upgrading transformers, accelerate, safetensors, huggingface_hub...", flush=True)
    run_cmd([
        sys.executable, "-m", "pip", "install", "-q", "-U",
        "transformers>=4.51.0", "accelerate", "safetensors", "huggingface_hub",
    ])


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


def choose_batch_size(model_id: str, thinking: str, vram_gb: float) -> int:
    low = model_id.lower()
    is_qwen35 = "3.5" in low
    is_small = any(s in low for s in ("0.5b", "0.6b", "0.8b"))
    if vram_gb >= 35:  # A100
        if is_qwen35:
            return 32 if thinking == "off" else 16
        return 64 if (is_small and thinking == "off") else 32
    if vram_gb >= 20:  # L4
        if is_qwen35:
            return 16 if thinking == "off" else 8
        return 32 if (is_small and thinking == "off") else 16
    return 16 if (is_small and thinking == "off" and not is_qwen35) else 8


def load_model(model_id: str, dtype):
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    base_kwargs = {
        "attn_implementation": "sdpa",
        "device_map": "auto",
        "trust_remote_code": True,
    }
    last_err = None
    for cls in (AutoModelForCausalLM, AutoModelForImageTextToText):
        for dtype_key in ("dtype", "torch_dtype"):
            try:
                return cls.from_pretrained(model_id, **{dtype_key: dtype}, **base_kwargs)
            except TypeError as e:
                last_err = e
                continue
            except (ValueError, KeyError) as e:
                last_err = e
                break
    raise RuntimeError(f"Could not load {model_id}: {last_err}")


def render_prompt(tokenizer, system: str, user: str, thinking: str) -> str:
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    try:
        return tokenizer.apply_chat_template(msgs, enable_thinking=(thinking == "on"), **kwargs)
    except TypeError:
        return tokenizer.apply_chat_template(msgs, **kwargs)


def decode_generation(tokenizer, gen_ids) -> str:
    raw = tokenizer.decode(gen_ids, skip_special_tokens=False)
    for tok in (tokenizer.eos_token, tokenizer.pad_token, "<|im_end|>", "<|endoftext|>", "<|im_start|>"):
        if tok:
            raw = raw.replace(tok, "")
    return raw.strip()


def run_generation_sweep(prompts_by_bench: dict[str, list[dict]]) -> tuple[list[Path], list[tuple[str, str]]]:
    import torch
    import transformers
    from transformers import AutoTokenizer

    assert torch.cuda.is_available(), "No CUDA GPU detected! Select L4 or A100 GPU in Runtime -> Change runtime type."
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    bf16_ok = torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16_ok else torch.float16
    print(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) | native bf16: {bf16_ok} | transformers {transformers.__version__}", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    def expected_rows(thinking: str) -> int:
        return sum(len(prompts_by_bench[b]) * BENCH_SAMPLING[(b, thinking)]["n"] for b in prompts_by_bench)

    grouped: dict[str, list[tuple[str, str, str, int]]] = {}
    for spec in MODEL_SPECS:
        grouped.setdefault(spec[0], []).append(spec)

    completed_files: list[Path] = []
    failed_models: list[tuple[str, str]] = []

    for model_id, specs in grouped.items():
        pending = []
        for _, tag, thinking, max_new_tokens in specs:
            out_path = OUT_DIR / f"{tag}.jsonl"
            if out_path.exists():
                n_existing = sum(1 for l in open(out_path, encoding="utf-8") if l.strip())
                if n_existing == expected_rows(thinking):
                    print(f"[SKIP] {tag} already complete ({n_existing} rows)", flush=True)
                    completed_files.append(out_path)
                    continue
            pending.append((tag, thinking, max_new_tokens, out_path))

        if not pending:
            continue

        print(f"\n==================== Loading {model_id} ====================", flush=True)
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

            for tag, thinking, max_new_tokens, out_path in pending:
                batch_size = choose_batch_size(model_id, thinking, vram_gb)
                out_rows = []
                sample_p = next(iter(prompts_by_bench.values()))[0]
                sample_rendered = render_prompt(tokenizer, sample_p["system"], sample_p["user"], thinking)
                print(f"[{tag}] batch={batch_size} | template tail: {sample_rendered[-80:]!r}", flush=True)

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
                    for start in range(0, len(jobs), batch_size):
                        batch = jobs[start : start + batch_size]
                        enc = tokenizer([j[2] for j in batch], return_tensors="pt", padding=True).to(model.device)
                        in_len = enc["input_ids"].shape[1]
                        with torch.no_grad():
                            out_ids = model.generate(**enc, **gen_kwargs)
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
                        done_n = min(start + batch_size, len(jobs))
                        if (start // batch_size) % 2 == 0 or done_n >= len(jobs):
                            print(f"  [{tag} | {bench}] {done_n}/{len(jobs)}", flush=True)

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

                with open(out_path, "w", encoding="utf-8") as f:
                    for r in out_rows:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                completed_files.append(out_path)
                print(f"Saved {len(out_rows)} rows -> {out_path}", flush=True)

        except Exception as e:
            print(f"[ERROR] Skipping {model_id}: {e}", flush=True)
            traceback.print_exc()
            failed_models.append((model_id, str(e)))
        finally:
            if model is not None:
                del model
            gc.collect()
            torch.cuda.empty_cache()

    print(f"\n=== Generation Complete: {len(completed_files)} ok, {len(failed_models)} failed ===", flush=True)
    if failed_models:
        print("Failed:", failed_models, flush=True)
    return completed_files, failed_models


def ensure_swift() -> None:
    swiftly_bin = Path.home() / ".local/share/swiftly/bin"
    if (swiftly_bin / "swift").exists():
        os.environ["PATH"] = f"{swiftly_bin}:{os.environ['PATH']}"
    if shutil.which("swift") and shutil.which("swiftc"):
        return

    print("\n=== Installing Swift toolchain via swiftly ===", flush=True)
    install_cmd = (
        "set -e; "
        "export DEBIAN_FRONTEND=noninteractive; "
        "apt-get update -qq && apt-get install -qq -y binutils gnupg2 libc6-dev "
        "libcurl4-openssl-dev libedit2 libpython3-dev libsqlite3-0 libxml2-dev "
        "libz3-dev pkg-config tzdata unzip zlib1g-dev >/dev/null 2>&1 || true; "
        "mkdir -p /tmp/swiftly_dl && cd /tmp/swiftly_dl; "
        "curl -fsSL https://download.swift.org/swiftly/linux/swiftly-$(uname -m).tar.gz | tar -xz; "
        "./swiftly init --quiet-shell-followup --assume-yes; "
        "export PATH=\"$HOME/.local/share/swiftly/bin:$PATH\"; "
        "swiftly install 6.4 --use || true; "
        "swift --version"
    )
    p = subprocess.run(["/bin/bash", "-lc", install_cmd], capture_output=True, text=True)
    print(p.stdout[-1500:], flush=True)
    if p.returncode != 0:
        print("swiftly stderr:", p.stderr[-1500:], flush=True)
        raise RuntimeError(f"Swift install failed ({p.returncode})")
    os.environ["PATH"] = f"{swiftly_bin}:{os.environ['PATH']}"

    smoke = subprocess.run(
        ["swiftc", "-swift-version", "5", "-Onone", "-", "-o", "/tmp/smoke_out"],
        input='print("__SMOKE_OK__")\n', text=True, capture_output=True,
    )
    assert smoke.returncode == 0, f"Smoke compile failed: {smoke.stderr}"
    smoke_run = subprocess.run(["/tmp/smoke_out"], text=True, capture_output=True)
    assert "__SMOKE_OK__" in smoke_run.stdout, f"Smoke run failed: {smoke_run.stdout} {smoke_run.stderr}"
    print("Swift smoke test PASSED!", flush=True)


def score_and_bundle() -> None:
    ensure_swift()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    n_workers = min(8, max(2, os.cpu_count() or 4))
    print(f"\n=== Scoring all runs in {OUT_DIR} with {n_workers} workers ===", flush=True)
    run_cmd([
        sys.executable, "-u", "-m", "eval.score", str(OUT_DIR),
        "--backend", "colab",
        "--workers", str(n_workers),
        "--out-dir", str(RESULTS_DIR),
        "--summary", str(RESULTS_DIR / "baseline_summary.md"),
    ], cwd=REPO_DIR)

    print("\n================ BASELINE SUMMARY ================", flush=True)
    print((RESULTS_DIR / "baseline_summary.md").read_text(encoding="utf-8"), flush=True)
    print("================ END SUMMARY ================", flush=True)

    # Compact results-only base64 archive printed to stdout as guaranteed recovery path
    res_buf = io.BytesIO()
    with tarfile.open(fileobj=res_buf, mode="w:gz") as tf:
        for p in sorted(RESULTS_DIR.glob("*")):
            if p.is_file():
                tf.add(p, arcname=p.name)
    res_b64 = base64.b64encode(res_buf.getvalue()).decode("ascii")
    print("===BEGIN_RESULTS_TAR_GZ_B64===", flush=True)
    for i in range(0, len(res_b64), 120):
        print(res_b64[i : i + 120], flush=True)
    print("===END_RESULTS_TAR_GZ_B64===", flush=True)

    # Full tarball (raw JSONLs + scored results)
    tar_path = Path("/content/baseline_sweep_outputs.tar.gz")
    with tarfile.open(tar_path, "w:gz") as tf:
        for p in sorted(OUT_DIR.glob("*.jsonl")):
            tf.add(p, arcname=f"runs/{p.name}")
        for p in sorted(RESULTS_DIR.glob("*")):
            if p.is_file():
                tf.add(p, arcname=f"results/{p.name}")
    print(f"Bundled {tar_path} ({tar_path.stat().st_size / 1024:.1f} KB)", flush=True)
    print("ALL_DONE_SWEEP_AND_SCORE", flush=True)


def main() -> None:
    t0 = time.time()
    ensure_packages()
    prompts_by_bench = prepare_prompts()
    run_generation_sweep(prompts_by_bench)
    score_and_bundle()
    print(f"Total Phase 0 elapsed: {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
