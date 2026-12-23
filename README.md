# SwiftFineTunedModelv1

Building a **sub-1B Qwen model specialized for Swift code generation** via compiler-verified SFT and compiler-in-the-loop RL (GRPO / RLVR), benchmarked on **MacPaw SwiftEval-25** and **MultiPL-E `humaneval-swift`**.

**Published models on Hugging Face:** [`DavidOrtegit123/SwiftCoder-0.5B-RLVR`](https://huggingface.co/DavidOrtegit123/SwiftCoder-0.5B-RLVR) (`494M` params, `bf16` `988 MB`; Apache 2.0 base model, [mixed training data licenses](release/MODEL_CARD.md#data-sources-and-licenses)) and [`DavidOrtegit123/SwiftCoder-1.5B-RLVR`](https://huggingface.co/DavidOrtegit123/SwiftCoder-1.5B-RLVR).

**Full results, methods and lessons:** [`RESULTS.md`](RESULTS.md).

**Status (December 2026):** work on the 0.5B model is complete. The published release is the final version.

## Historical results (`Swift 6.4.3`, `-swift-version 5 -Onone`)

> **Benchmark overlap.** We used automated overlap checks during data preparation. They missed translated solutions and modified versions of HumanEval tasks. A later audit of the shared v3 supervised training data flagged direct matches to 38 of 158 HumanEval-Swift tasks, including six flagged only on uncertain evidence. Counting modified variants raises the total to 84. Other overlaps may remain. The full-set pass and compile rates are historical measurements. They cannot establish how much the models improved on unseen tasks. We also compared candidate checkpoints using public benchmark results. See the [appendix](#appendix-humaneval-swift-overlap-audit) for task numbers and definitions.

**0.5B checkpoint.** The bf16 release passed 66 of 158 tasks (41.8%) in the historical greedy run. In December 2026 we scored it again next to the base model with identical settings. On the 120 tasks without a direct match in its training data it scored 41.7% against 24.6%: **+17.1 points, 95% CI +10.0 to +24.6**. Two things may make that gain look larger than it is: the audit can miss overlap, and the release was chosen using public benchmark results. See [the matched comparison](#matched-comparison-with-the-base-model-december-2026).

The table records historical full-set measurements, including compile rates. Parenthesized differences are full-set differences from the base row, not estimates of improvement on unseen tasks. SwiftEval-25 overlap has not been audited to the same standard. The "Thinking" column describes the prompting protocol only. These runs were scored on Google Colab with the Linux-local runner in `eval/sandbox.py`, not the Docker sandbox; see [RESULTS](RESULTS.md#setup).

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
| **`qwen2.5-coder-0.5b-soup-v3-a35` *(published release)*** | **0.5B** | `off` | **15.2%** (+7.2) | **32.0%** | **31.2%** (+18.4) | **41.8%** (+16.5) | **75.9%** (+25.9) |
| `qwen2.5-coder-1.5b-ref` *(reference)* | 1.5B | `off` | 7.2% | — | 7.2% | 40.5% | 69.6% |
| `qwen3-1.7b-nothink-ref` *(reference)* | 1.7B | `off` | 11.2% | — | 15.2% | 40.5% | 67.7% |

**Summary of the historical measurements:**
- `0.5B Soup(SFT v3, GRPO v3, α=0.35)` (`494M` params) scored `15.2%` `pass@1`, `32.0%` `pass@5` and `31.2%` compile on MacPaw SwiftEval-25, and `41.8%` `pass@1` and `75.9%` compile on MultiPL-E `humaneval-swift` (full set). Reference rows give context. We make no claim of independent held-out gains or of superiority over the larger reference models. The candidate was chosen by comparing public benchmark results.
- Built on an **80/20 hybrid budget**: ~80% free Hugging Face Swift corpora verified via parallel `swiftc` + about `$4.52` of recorded off-peak DeepSeek API usage (`794` Docker-verified unit-test tasks) + `~27` total Google Colab L4 compute units across all experiments.

## Round 4 research note (December 2026)

Round 4 built a private, calibrated measurement tier rather than a new release. It has 200 contract-checked Swift task families, split into a 100-family development half and a 100-family sealed half that remains locked and unused. On the development half, using frozen decoding with two seeds and a paired task bootstrap:

| Model | pass@1 | Compile |
|---|---:|---:|
| Stock `Qwen2.5-Coder-0.5B-Instruct` | 19.0% | 44.0% |
| Stock + full SFT on 187 compiler-verified rows | 39.5% | 71.0% |
| Published `SwiftCoder-0.5B-RLVR` | 41.5% | 80.5% |

- **The SFT gain is clear.** The 187-row SFT gained +20.5 points over stock (95% CI +10.5 to +30.5).
- **The release comparison is unresolved.** The release's +2.0 points over the 187-row model has a 95% CI of −8.0 to +12.0. The tier can neither separate the two models nor show that they are equivalent. Public tasks later did separate them (see Round 5).
- **Authorship caveat.** The tier tasks were written by DeepSeek. All trained models saw DeepSeek-authored data, and stock did not.
- **No clear transfer.** On public HumanEval-Swift, under the same decoding, the 187-row model scored 27.8% against stock's 25.6%: +2.2 points, 95% CI −3.8 to +8.2. Compilation rose from 56.3% to 68.4%. One plausible reason is shared authorship: DeepSeek wrote the tier tasks and the training rows. Difficulty, task mix and prompt format also differ, so the cause is not isolated.

The released checkpoint is unchanged. Details are in [`RESULTS.md`](RESULTS.md#round-4-a-private-calibrated-measurement-tier).

## Matched comparison with the base model (December 2026)

| HumanEval-Swift tasks | Base model | This release | Difference | 95% CI |
|---|---:|---:|---:|---|
| **120, no direct match in training** | 24.6% | **41.7%** | **+17.1** | +10.0 to +24.6 |
| 74, also excluding modified variants | 29.1% | 48.0% | +18.9 | +9.5 to +29.1 |
| All 158 | 25.6% | 43.0% | +17.4 | +10.8 to +24.1 |

Both models answered every task twice (seeds 101 and 202, temperature 0.2, top-p 0.95, `bf16`) and were scored in the same Docker `swift:6.4` image with no network. Intervals come from a paired bootstrap over tasks. On all 158 tasks, 78.8% of the release's answers compiled, against 56.3% for the base model.

- **The overlap lists are a lower bound.** Undetected overlap could still raise the release's score on the filtered tasks. The 120 tasks also include task 118, which appeared in the validation split.
- **The release was selected on public benchmarks.** Its soup weight was chosen by comparing scores that included HumanEval-Swift, so the gain is probably somewhat optimistic.
- **This comparison was not planned in advance.** It came out of a check of the release against a newer model.

## Round 5 research note (December 2026)

Round 5 retrained the 0.5B base model on 835 compiler-verified rows (740 from DeepSeek, 95 from Exercism) with a corrected trainer, followed by 180 steps of compiler-reward GRPO. The goals were set before training: beat the 187-row model on the private tier and beat the base model on HumanEval-Swift.

| Comparison | Round 5 | Reference | Difference | 95% CI |
|---|---:|---:|---:|---|
| Private tier, vs 187-row model *(goal 1, met)* | 50.5% | 39.5% | +11.0 | +1.5 to +20.5 |
| HumanEval-Swift, vs base model *(goal 2, missed)* | 29.7% | 25.6% | +4.1 | −3.2 to +11.4 |
| HumanEval-Swift, 120 tasks, vs the release | 29.6% | 41.7% | −12.1 | −20.0 to −4.6 |

- **The release stays.** On public tasks the Round 5 model compiles as often as the release (78.8%) but solves fewer problems.
- **The private gain is narrow.** DeepSeek wrote both the private tasks and most of the training rows, so part of the gain may be shared style.
- **Data size and variety are the likely reason for the gap.** The release saw 5,367 varied SFT rows and Round 5 saw 835. We have not tested this.

Details are in [`RESULTS.md`](RESULTS.md#round-5-a-clean-retraining-that-did-not-replace-the-release).

## Round 6 research note (December 2026)

Round 6 asked whether several times more unique, compiler-verified Swift data would improve the 0.5B model. **We stopped before training, because we could not show that the new data was clean enough.** The question is still open.

**First, a wider public test.** We added MBPP-Swift (396 tasks) to HumanEval-Swift (158) and scored the Round 5 model before and after its reinforcement learning (RL) step:

| 554 public tasks | pass@1 | Difference | 95% CI |
|---|---:|---:|---|
| Base model | 30.3% | | |
| Round 5, before RL | 32.3% | +2.0 vs base | −1.4 to +5.4 |
| Round 5, after RL | 33.9% | +1.6 vs before RL | −1.4 to +4.6 |

The RL step had no clear effect. The release is not in this table because it trained on MBPP-Swift.

**Then, the data.** The source was [`nvidia/OpenCodeInstruct`](https://huggingface.co/datasets/nvidia/OpenCodeInstruct) (CC BY 4.0). It contains reworded HumanEval and MBPP tasks, so every row had to be checked against the benchmarks. We set the limits before each check:

| Check of 300 random rows | Benchmark tasks found | Most allowed |
|---|---:|---:|
| After automatic filters and reading the closest matches | 3 | 2 |
| After reading all remaining rows | 5 | 2 |
| After an LLM judge removed suspicious rows | 3 | 2 |

- **The last result was close.** Two AI reviewers from different model families read the rows separately and disagreed on some pairs. One of the three matches is debatable, but the rule for counting them was fixed first, so the stop stands.
- **Text matching was not enough.** Reworded tasks often share almost no text with the original. Running one task's solution on another task's tests found repeats that text checks missed.
- **What we would do next time:** build a private test first, then collect data. Large sets of small coding tasks tend to repeat public benchmarks.

## Roadmap

1. **Phase 0 — Water-Testing Baseline Sweep (Done)**
   Scored 6 baselines in Swift 6.4.3 and locked `Qwen/Qwen2.5-Coder-0.5B-Instruct` (`thinking=off`).
2. **Phase 1 — Compiler-Verified Swift Data Engine (Done — Rounds 1–3)**
   Built `5,367` Swift-6.4.3-verified 80/20 hybrid SFT rows + `1,184` unit-test-verified RL problems (`303` DeepSeek context/protocol + `491` DeepSeek algo + `390` `mbpp-swift`), screened against the benchmarks with `data_gen/dedup.py`. A later audit found this screen missed translated solutions and modified HumanEval variants (see the overlap note above).
3. **Phase 2 — Full `bf16` SFT (Done — v1, v2, v3)**
   Full-set HumanEval-Swift moved from `30.4%` → `33.5%` → `39.9%` and SwiftEval-25 reached `12.0%` (`28.0%` `pass@5`) on Colab L4 (historical measurements).
4. **Phase 3 — Compiler-Reward GRPO (RLVR) & Model Soup (Done — v1, v2, v3)**
   Balanced `40/60` stratified GRPO v3 (`41.1%` HE / `79.7%` compile / `28.0%` SE compile) + `Soup(α=0.35)` (`15.2%` SE / `32.0%` SE `pass@5` / `41.8%` HE), all historical full-set measurements.
5. **Phase 4 — Release & Quantization (Done)**
   Published [`DavidOrtegit123/SwiftCoder-0.5B-RLVR`](https://huggingface.co/DavidOrtegit123/SwiftCoder-0.5B-RLVR) on Hugging Face, exported Apple Silicon MLX `8-bit` (`523 MB`: `40.5%` HE / `77.2%` compile, `8.8%` SE) and `4-bit` (`276 MB`: `33.5%` HE, `7.2%` SE) quantizations, and scored the MLX variants in Docker `swift:6.4` ([`release/MODEL_CARD.md`](release/MODEL_CARD.md)).

## Evaluation benchmarks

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
├── RESULTS.md                 # Full results, methods and lessons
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
└── results/                   # Scored JSON reports
```

---

## Appendix: HumanEval-Swift overlap audit

This appendix is embedded verbatim in both model cards and the README. It lists task numbers and definitions only, with no raw training rows.

**Scope.** After release we audited the v3 supervised training data, the validation split used to pick checkpoints, and the RL problem pool (6,788 rows in all) against all 158 MultiPL-E `humaneval-swift` tasks. Task numbers below are the number in the task name (`HumanEval_<n>_…`). We classified each candidate pair by hand against fixed criteria written before the review. The audit covered HumanEval-Swift only. We have not audited SwiftEval-25 overlap to the same standard.

**Definitions.**
- **Strict:** a training row contains the task itself, either as its specification or as a solution in any language (translations included).
- **Strict, uncertain:** strict tasks that rest on uncertain evidence. Without them the strict count is 32 instead of 38.
- **Broad:** strict tasks plus tasks whose modified or evolved variants appear in training.
- **Functional only:** tasks not in the broad set that match a generic textbook exercise. This reflects equivalent content, not copying.

These lists are a lower bound. Detection was lexical and can miss renamed or translated variants, so more overlap may remain. Exposure means a matching row was present in training. It does not show that a model memorized it. Every derived training row came from supervised data built from public evolved-instruction and translation sources. The RL pool contained none.

| Scope | Level | Count | Task numbers |
|---|---|---:|---|
| Training | Strict | 38 | 3, 5, 6, 7, 9, 10, 20, 23, 27, 31, 36, 39, 42, 45, 47, 48, 57, 59, 60, 64, 70, 72, 74, 75, 84, 91, 100, 104, 115, 116, 121, 124, 135, 143, 153, 154, 158, 160 |
| Training | Strict, uncertain only | 6 | 7, 10, 48, 57, 115, 135 |
| Training | Broad (includes strict) | 84 | 1, 2, 3, 5, 6, 7, 9, 10, 20, 23, 25, 27, 28, 29, 30, 31, 33, 36, 37, 39, 41, 42, 45, 47, 48, 51, 52, 57, 59, 60, 63, 64, 65, 67, 68, 70, 71, 72, 74, 75, 79, 80, 83, 84, 85, 91, 94, 99, 100, 101, 102, 103, 104, 105, 108, 109, 110, 111, 113, 115, 116, 117, 119, 121, 124, 125, 126, 128, 130, 135, 136, 140, 141, 143, 145, 147, 149, 151, 153, 154, 155, 158, 160, 163 |
| Training | Functional only | 7 | 13, 35, 43, 53, 55, 58, 96 |
| Validation | Strict | 2 | 64, 118 |
| Validation | Broad (includes strict) | 8 | 30, 47, 64, 110, 118, 135, 140, 158 |
| RL pool | Functional only | 2 | 31, 57 |

Task 118 appears in validation only. Tasks 31 and 57 are also strict training matches; the RL pool matches are functional.
