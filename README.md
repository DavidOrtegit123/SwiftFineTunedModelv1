# SwiftFineTunedModelv1

Building a **sub-1B Qwen model specialized for Swift code generation** via compiler-verified SFT and compiler-in-the-loop RL (GRPO / RLVR), benchmarked rigorously on **MacPaw SwiftEval-25** and **MultiPL-E `humaneval-swift`**.

## Results (`Swift 6.4.3`, `-swift-version 5 -Onone`)

| Model / Stage | Params | Thinking | SwiftEval-25 pass@1 | SwiftEval-25 compile | HumanEval-Swift pass@1 | HumanEval-Swift compile | Mean tok |
|---|---:|---|---:|---:|---:|---:|---:|
| `qwen3.5-0.8b-nothink` *(baseline)* | 0.8B | `off` | 0.0% | 4.0% | 9.5% | 38.6% | 217 |
| `qwen3-0.6b-nothink` *(baseline)* | 0.6B | `off` | 0.0% | 7.2% | 13.9% | 40.5% | 105 |
| `qwen3-0.6b-think` *(baseline)* | 0.6B | `on` | 3.2% | 5.6% | 13.9% | 22.1% | 1272 |
| `qwen2.5-coder-0.5b` *(selected base)* | 0.5B | `off` | 8.0% | 12.8% | 25.3% | 50.0% | 171 |
| `qwen2.5-coder-0.5b-sft-v1` | 0.5B | `off` | 8.0% | 13.6% | 30.4% (+5.1) | 63.9% (+13.9) | 113 |
| `qwen2.5-coder-0.5b-sft-v1-grpo-v1` | 0.5B | `off` | 8.0% | 13.6% | 30.4% (+5.1) | 67.7% (+17.7) | 112 |
| **`qwen2.5-coder-0.5b-sft-v2`** | **0.5B** | `off` | **12.0%** (`pass@5` **16.0%**) | 16.0% | 33.5% (+8.2) | 65.2% (+15.2) | 148 |
| **`qwen2.5-coder-0.5b-sft-v2-grpo-v2`** | **0.5B** | `off` | 6.4% | **18.4%** (+5.6) | **39.2%** (+13.9) | **73.4%** (+23.4) | 141 |
| `qwen2.5-coder-0.5b-soup-a50` | 0.5B | `off` | 7.2% | **18.4%** | 38.0% (+12.7) | 72.2% (+22.2) | 130 |
| `qwen2.5-coder-1.5b-ref` *(target to beat)* | 1.5B | `off` | 7.2% | 7.2% | 40.5% | 69.6% | 169 |
| `qwen3-1.7b-nothink-ref` *(target to beat)* | 1.7B | `off` | 11.2% | 15.2% | 40.5% | 67.7% | 151 |

**Key takeaways:**
- **`0.5B SFT v2`** beats **both** `Qwen2.5-Coder-1.5B` (`7.2%`) and `Qwen3-1.7B` (`11.2%`) on **MacPaw SwiftEval-25** (`12.0%` `pass@1`, `16.0%` `pass@5`) after cutting `redeclaration` errors by **91%** (`46 → 4`).
- **`0.5B GRPO v2`** jumps **`+13.9 pp`** on **HumanEval-Swift** (`25.3% → 39.2%`, within `1.3 pp` of 3.4× larger `Qwen3-1.7B`) and beats **both** `1.5B` and `1.7B` on compile rate across both benchmarks (`73.4%` HumanEval-Swift, `18.4%` SwiftEval-25).
- Full analysis and error buckets: [`results/ablation_summary.md`](results/ablation_summary.md).

## Roadmap

1. **Phase 0 — Water-Testing Baseline Sweep (Done)**
   Scored 6 baselines in Swift 6.4.3 and locked `Qwen/Qwen2.5-Coder-0.5B-Instruct` (`thinking=off`).
2. **Phase 1 — Compiler-Verified Swift Dataset (Done — Rounds 1 & 2)**
   Built `1,975` Swift-6.4.3-verified SFT rows (including `111` deterministic context splits + `32` 2-stage protocol tasks + `437` unit-test-verified `mbpp-swift` solutions + `800` `swiftc`-verified open HF Swift instructions) and `447` unit-tested RL problems, strictly deduplicated against held-out benchmarks via `data_gen/dedup.py`.
3. **Phase 2 — Full `bf16` SFT (Done — v1 & v2)**
   Trained full `bf16` SFT on Colab L4 (`sft-v1` → `30.4%` HE; `sft-v2` → `12.0%` SwiftEval-25 / `33.5%` HE).
4. **Phase 3 — Compiler-Reward GRPO (RLVR) (Done — v1 & v2; Round 3 balanced RL optional)**
   Trained live Swift 6.4.3 compiler + unit-test GRPO (`grpo-v2` → `39.2%` HE / `73.4%` HE compile / `18.4%` SwiftEval compile).
5. **Phase 4 — Release & Quantization (Next)**
   Optionally run Round 3 balanced protocol+algorithmic GRPO v3, then publish model card, weights, and MLX/CoreML/GGUF quantizations on Hugging Face.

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
