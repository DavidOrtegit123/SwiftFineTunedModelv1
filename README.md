# SwiftFineTunedModelv1

Building a **sub-1B Qwen model specialized for Swift code generation** via compiler-verified SFT and compiler-in-the-loop RL (GRPO / RLVR), benchmarked rigorously on **MacPaw SwiftEval-25** and **MultiPL-E `humaneval-swift`**.

## Roadmap

1. **Phase 0 — Water-Testing Baseline Sweep (Current)**
   Measure stock sub-1B Qwen candidates against larger base references on both Swift benchmarks, plus a compiler/runtime failure taxonomy (`String.Index`, optionals, strict typing, protocol conformance, syntax, etc.).
   - Candidates (`<1B`):
     - `Qwen/Qwen2.5-Coder-0.5B-Instruct`
     - `Qwen/Qwen3-0.6B` (`thinking=off` and `thinking=on`)
     - `Qwen/Qwen3.5-0.8B` (`thinking=off` and `thinking=on`)
   - Reference targets to beat:
     - `Qwen/Qwen2.5-Coder-1.5B-Instruct`
     - `Qwen/Qwen3-1.7B` (`thinking=off`)
2. **Phase 1 — Compiler-Verified Swift Dataset**
   Curate and synthesize diverse Swift problems + unit tests (MultiPL-T style), keeping only solutions that compile and pass inside the disposable Docker `swift:6.4` sandbox (zero overlap with held-out benchmarks).
3. **Phase 2 — Full `bf16` SFT**
   Fine-tune the winning `<1B` base candidate on Google Colab (L4/A100).
4. **Phase 3 — Compiler-Reward GRPO (RLVR)**
   Reinforcement learning with verifiable `swiftc` compile + unit-test pass rewards.
5. **Phase 4 — Release & Quantization**
   Publish weights, MLX/CoreML/GGUF exports, and full Base → SFT → SFT+GRPO ablations.

## Benchmarks (Held-Out Eval Only)

| Benchmark | Problems | Protocol | Source |
|---|---:|---|---|
| **SwiftEval-25** | 25 Linux-runnable (excludes Apple-only IDs 3, 23, 25) | `n=5`, `temp=0.2, top_p=0.95` (thinking off) / `temp=0.6, top_p=0.95, top_k=20` (thinking on) | MacPaw Research (FORGE'25 / ICSE'25) |
| **MultiPL-E `humaneval-swift`** | 158 | `n=1`, greedy (`temp=0.0`, thinking off) / `temp=0.6, top_p=0.95, top_k=20` (thinking on) | `nuprl/MultiPL-E` (`humaneval-swift`) |

## Quickstart (Phase 0 Baseline Sweep)

### 1. Generate completions on Google Colab (~15–25 min on L4, ~1–2 compute units)
Open [`notebooks/01_baseline_sweep.ipynb`](notebooks/01_baseline_sweep.ipynb) in Google Colab (**Runtime → L4 GPU**), run all cells, and download `baseline_sweep_outputs.tar.gz`.

### 2. Score locally in Docker `swift:6.4` (0 Colab units)
Extract the tarball into `data/runs/` and score in the isolated `--network none` Docker sandbox:

```bash
mkdir -p data/runs
tar -xzf baseline_sweep_outputs.tar.gz -C data/runs
uv run python -m eval.score data/runs/ --workers 4 --summary results/baseline_summary.md
```

### Re-exporting prompts (if needed)
```bash
uv run python -m eval.benchmarks export --out data/eval/baseline_prompts.jsonl
```

## Repo Layout

```text
├── eval/
│   ├── benchmarks.py          # Prompt export, <think>/code extraction, Swift assembly
│   ├── fetch_humaneval_swift.py
│   ├── sandbox.py             # Disposable Docker swift:6.4 --network none runner
│   ├── score.py               # pass@1, pass@5, compile rate, error taxonomy, MD table
│   └── xctest_shim.swift      # Minimal XCTest shim for SwiftEval on Linux
├── data/eval/
│   ├── swifteval/problems.jsonl
│   ├── humaneval_swift.jsonl
│   └── baseline_prompts.jsonl # 183 exported prompts fetched directly by Colab
├── notebooks/
│   └── 01_baseline_sweep.ipynb
└── results/                   # Scored JSON reports & baseline_summary.md
```
