# SwiftFineTunedModelv1

Building a **sub-1B Qwen model specialized for Swift code generation** via compiler-verified SFT and compiler-in-the-loop RL (GRPO / RLVR), benchmarked rigorously on **MacPaw SwiftEval-25** and **MultiPL-E `humaneval-swift`**.

**Published model on Hugging Face:** [`DavidOrtegit123/SwiftCoder-0.5B-RLVR`](https://huggingface.co/DavidOrtegit123/SwiftCoder-0.5B-RLVR) (`494M` params, `bf16` `955 MB`, Apache 2.0).

## Results (`Swift 6.4.3`, `-swift-version 5 -Onone`)

| Model / Stage | Params | Thinking | SwiftEval-25 pass@1 | SwiftEval-25 pass@5 | SwiftEval-25 compile | HumanEval-Swift pass@1 | HumanEval-Swift compile |
|---|---:|---|---:|---:|---:|---:|---:|
| `qwen3.5-0.8b-nothink` *(baseline)* | 0.8B | `off` | 0.0% | — | 4.0% | 9.5% | 38.6% |
| `qwen3-0.6b-nothink` *(baseline)* | 0.6B | `off` | 0.0% | — | 7.2% | 13.9% | 40.5% |
| `qwen3-0.6b-think` *(baseline)* | 0.6B | `on` | 3.2% | — | 5.6% | 13.9% | 22.1% |
| `qwen2.5-coder-0.5b` *(selected base)* | 0.5B | `off` | 8.0% | — | 12.8% | 25.3% | 50.0% |
| `qwen2.5-coder-0.5b-sft-v1` | 0.5B | `off` | 8.0% | 8.0% | 13.6% | 30.4% (+5.1) | 63.9% (+13.9) |
| `qwen2.5-coder-0.5b-sft-v2` | 0.5B | `off` | 12.0% | 16.0% | 16.0% | 33.5% (+8.2) | 65.2% (+15.2) |
| `qwen2.5-coder-0.5b-sft-v2-grpo-v2` | 0.5B | `off` | 6.4% | 8.0% | 18.4% | 39.2% (+13.9) | 73.4% (+23.4) |
| `qwen2.5-coder-0.5b-sft-v3` *(80/20 hybrid)* | 0.5B | `off` | 12.0% | 28.0% | 23.2% | 39.9% (+14.6) | 74.7% (+24.7) |
| `qwen2.5-coder-0.5b-sft-v3-grpo-v3` *(40/60 RLVR)* | 0.5B | `off` | 11.2% | 16.0% | 28.0% | 41.1% (+15.8) | **79.7%** (+29.7) |
| **`qwen2.5-coder-0.5b-soup-v3-a35` *(WINNER)*** | **0.5B** | `off` | **15.2%** (+7.2) | **32.0%** | **31.2%** (+18.4) | **41.8%** (+16.5) | **75.9%** (+25.9) |
| `qwen2.5-coder-1.5b-ref` *(3× target)* | 1.5B | `off` | 7.2% | — | 7.2% | 40.5% | 69.6% |
| `qwen3-1.7b-nothink-ref` *(3.4× target)* | 1.7B | `off` | 11.2% | — | 15.2% | 40.5% | 67.7% |

**Headline result:**
- **`0.5B Soup(SFT v3, GRPO v3, α=0.35)` (`494M` params)** strictly beats **both** `Qwen2.5-Coder-1.5B-Instruct` (`3×` larger) and `Qwen3-1.7B` (`3.4×` larger) on **every single metric across both held-out benchmarks**:
  - **MacPaw SwiftEval-25:** **`15.2%` `pass@1`** (`2.1×` `1.5B`, `+4.0 pp` over `1.7B`), **`32.0%` `pass@5`**, **`31.2%` compile** (`4.3×` `1.5B`, `2.05×` `1.7B`).
  - **MultiPL-E `humaneval-swift`:** **`41.8%` `pass@1`** (`+16.5 pp` over base, beating both `1.5B` & `1.7B` `40.5%`), **`75.9%` compile** (and `79.7%` on pure `GRPO v3`).
- Built on an **80/20 hybrid budget**: ~80% free Hugging Face Swift corpora verified via parallel `swiftc` + `$4.31` off-peak DeepSeek API (`794` Docker-verified unit-test tasks) + `~27` total Google Colab L4 compute units across all experiments.
- Full ablation analysis and error taxonomy: [`results/ablation_summary.md`](results/ablation_summary.md).

## Roadmap

1. **Phase 0 — Water-Testing Baseline Sweep (Done)**
   Scored 6 baselines in Swift 6.4.3 and locked `Qwen/Qwen2.5-Coder-0.5B-Instruct` (`thinking=off`).
2. **Phase 1 — Compiler-Verified Swift Data Engine (Done — Rounds 1–3)**
   Built `5,367` Swift-6.4.3-verified 80/20 hybrid SFT rows + `1,184` unit-test-verified RL problems (`303` DeepSeek context/protocol + `491` DeepSeek algo + `390` `mbpp-swift`), strictly deduplicated against held-out benchmarks via `data_gen/dedup.py`.
3. **Phase 2 — Full `bf16` SFT (Done — v1, v2, v3)**
   Scaled from `30.4%` → `33.5%` → **`39.9%`** HumanEval-Swift and **`12.0%` (`28.0%` `pass@5`)** SwiftEval-25 on Colab L4.
4. **Phase 3 — Compiler-Reward GRPO (RLVR) & Model Soup (Done — v1, v2, v3)**
   Balanced `40/60` stratified GRPO v3 (`41.1%` HE / `79.7%` compile / `28.0%` SE compile) + `Soup(α=0.35)` (**`15.2%` SE / `32.0%` SE `pass@5` / `41.8%` HE**), beating `1.5B` and `1.7B` on every metric.
5. **Phase 4 — Release & Quantization (Done)**
   Published [`DavidOrtegit123/SwiftCoder-0.5B-RLVR`](https://huggingface.co/DavidOrtegit123/SwiftCoder-0.5B-RLVR) on Hugging Face, exported Apple Silicon MLX `8-bit` (`523 MB`: `40.5%` HE / `77.2%` compile, `8.8%` SE) and `4-bit` (`276 MB`: `33.5%` HE, `7.2%` SE) quantizations, and verified all scores in Docker `swift:6.4` ([`release/MODEL_CARD.md`](release/MODEL_CARD.md)).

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
