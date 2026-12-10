"""Phase 4: Local Apple Silicon Quantization (MLX + GGUF) & Docker Swift 6.4 Verification.

Given a Hugging Face model ID (or local bf16 checkpoint directory), this script:
  1. Converts the model to MLX 8-bit and MLX 4-bit (via `mlx_lm.convert`).
  2. Benchmarks the quantized MLX models on SwiftEval-25 (n=5) and HumanEval-Swift (n=1)
     using Apple Silicon MLX inference + our disposable Docker `swift:6.4` sandbox (`eval/score.py`).
  3. Optionally exports GGUF (`F16`, `Q8_0`, `Q4_K_M`) + Ollama `Modelfile` if `llama.cpp` tools
     are available, and uploads artifacts + Model Card to Hugging Face.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))


def run_mlx_eval(model_dir: Path, tag: str, *, workers: int = 4) -> dict:
    """Generate SwiftEval-25 + HumanEval-Swift completions via MLX and score in Docker swift:6.4."""
    import mlx.core as mx
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    print(f"\n=== MLX Eval: {tag} ({model_dir}) ===", flush=True)
    model, tokenizer = load(str(model_dir))

    prompts_path = REPO_DIR / "data/eval/baseline_prompts.jsonl"
    prompts_by_bench: dict[str, list[dict]] = {}
    with open(prompts_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                prompts_by_bench.setdefault(r["benchmark"], []).append(r)

    bench_cfg = {
        "swifteval": {"n": 5, "temp": 0.2, "top_p": 0.95},
        "humaneval_swift": {"n": 1, "temp": 0.0, "top_p": 1.0},
    }

    out_rows = []
    for bench, prompts in prompts_by_bench.items():
        cfg = bench_cfg[bench]
        sampler = make_sampler(temp=cfg["temp"], top_p=cfg["top_p"])
        mx.random.seed(42)
        t0 = time.time()
        bench_rows = []
        for idx, p in enumerate(prompts):
            msgs = [
                {"role": "system", "content": p["system"]},
                {"role": "user", "content": p["user"]},
            ]
            rendered = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            for k in range(cfg["n"]):
                txt = generate(
                    model,
                    tokenizer,
                    prompt=rendered,
                    max_tokens=1024,
                    sampler=sampler,
                    verbose=False,
                )
                n_tok = len(tokenizer.encode(txt))
                bench_rows.append({
                    "tag": tag,
                    "model_id": str(model_dir),
                    "thinking": "off",
                    "benchmark": bench,
                    "problem_id": p["problem_id"],
                    "sample": k,
                    "text": txt.strip(),
                    "gen_tokens": n_tok,
                    "temp": cfg["temp"],
                    "top_p": cfg["top_p"],
                    "top_k": 0,
                    "max_new_tokens": 1024,
                    "seed": 42,
                })
            if (idx + 1) % 25 == 0 or (idx + 1) == len(prompts):
                print(f"  [{tag} | {bench}] {idx + 1}/{len(prompts)} ({time.time() - t0:.1f}s)", flush=True)
        secs = round(time.time() - t0, 2)
        for r in bench_rows:
            r["bench_gen_seconds"] = secs
        out_rows.extend(bench_rows)

    runs_dir = REPO_DIR / "data/runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    run_jsonl = runs_dir / f"{tag}.jsonl"
    with open(run_jsonl, "w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    results_dir = REPO_DIR / "results"
    summary_md = results_dir / f"{tag}_summary.md"
    subprocess.run(
        [
            sys.executable, "-u", "-m", "eval.score", str(run_jsonl),
            "--backend", "docker",
            "--workers", str(workers),
            "--out-dir", str(results_dir),
            "--summary", str(summary_md),
        ],
        cwd=str(REPO_DIR),
        check=True,
    )
    print("\n" + summary_md.read_text(encoding="utf-8"), flush=True)
    return json.loads((results_dir / f"{tag}.json").read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="HF repo ID or local path to bf16 soup_v3_a35 checkpoint.")
    ap.add_argument("--out-root", type=Path, default=REPO_DIR / "checkpoints/release")
    ap.add_argument("--bits", nargs="+", type=int, default=[8, 4], help="MLX quantization bit-widths to export.")
    ap.add_argument("--workers", type=int, default=4, help="Docker swift:6.4 scoring workers.")
    ap.add_argument("--skip-eval", action="store_true")
    args = ap.parse_args()

    args.out_root.mkdir(parents=True, exist_ok=True)
    for b in args.bits:
        mlx_dir = args.out_root / f"swiftcoder-0.5b-mlx-{b}bit"
        if not (mlx_dir / "config.json").exists():
            print(f"\n=== Converting {args.source} -> MLX {b}-bit ({mlx_dir}) ===", flush=True)
            subprocess.run(
                [
                    sys.executable, "-m", "mlx_lm", "convert",
                    "--hf-path", args.source,
                    "--mlx-path", str(mlx_dir),
                    "-q", "--q-bits", str(b),
                ],
                check=True,
            )
        if not args.skip_eval:
            run_mlx_eval(mlx_dir, f"swiftcoder-0.5b-mlx-{b}bit", workers=args.workers)


if __name__ == "__main__":
    main()
