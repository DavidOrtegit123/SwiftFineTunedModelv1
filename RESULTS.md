# Results

This page collects every measured result from the project, how each was obtained and what it can and cannot show. The [README](README.md) has the short version.

**Read this first.** The v3 training data overlaps HumanEval-Swift. A post-release audit found direct matches to 38 of the 158 tasks, and 84 when modified variants are counted (see the [README appendix](README.md#appendix-humaneval-swift-overlap-audit)). The v3 data trained every 0.5B v3, 1.5B and 3B checkpoint below. Their full-set HumanEval-Swift numbers are therefore historical measurements, not evidence of skill on unseen tasks. For the 0.5B release, Round 5 adds a matched comparison that leaves out the known overlap. SwiftEval-25 has not been audited to the same standard. Soup weights were also chosen by comparing public benchmark results, which inflates the winning row. Rounds 4 and 5 at the end are the only parts measured on private tasks.

## Setup

| | |
|---|---|
| Benchmarks | MacPaw SwiftEval-25 (25 Linux-runnable problems, 5 samples each, temperature 0.2, top-p 0.95). MultiPL-E `humaneval-swift` (158 problems, 1 greedy sample). |
| Toolchain | Swift 6.4.3 (the MLX rows used 6.4.2), `-swift-version 5 -Onone` |
| Sandbox | Two backends in [`eval/sandbox.py`](eval/sandbox.py). As far as the scripts and score files show, Rounds 1–3 benchmark completions, GRPO rewards and scores ran on Google Colab with the Linux-local runner, which applies process limits but no network isolation or read-only root. The MLX rows, the DeepSeek task verification and all scoring in Rounds 4 and 5 used disposable Docker `swift:6.4` containers with no network and a read-only root; Rounds 4 and 5 pinned the image by digest. Round 5 GRPO rewards ran on the Colab machine with the Linux-local runner. |
| Scoring | [`eval/score.py`](eval/score.py): pass@1, pass@5, compile rate and an error taxonomy. JSON score files in [`results/`](results/) cover the 1.5B and 3B runs, the 3B–7B references and the MLX rows. The 0.5B ladder and the 1.5B/1.7B references come from historical summaries; there is no per-task file for the historical bf16 0.5B release run. Round 5 scored the release again with per-task results, which are kept locally. |
| Compute | Google Colab L4 for training and generation, about 27 compute units across Rounds 1–3. Round 5 trained on an A100, about 38 units estimated from run time. |

## Recipe

1. **Base model.** Three sub-1B base models were scored in four configurations. `Qwen2.5-Coder-0.5B-Instruct` with thinking off led on both benchmarks; on HumanEval-Swift it scored 1.8–2.7× the others. With thinking on, Qwen3-0.6B ran out of tokens on 71 of 158 HumanEval-Swift tasks.
2. **Compiler-verified SFT data.** About 80% came from free Hugging Face Swift and code corpora, kept only if they compile under Swift 6.4.3. The other 20% were 794 unit-tested DeepSeek tasks, with about $4.52 of recorded API usage. The v3 set has 5,367 SFT rows. Deterministic "context splits" teach the model to use supplied declarations instead of redeclaring them, because redeclaration was SwiftEval's largest failure bucket.
3. **Compiler-reward GRPO (RLVR).** The reward comes from compiling and running unit tests with the Linux-local runner on Colab. GRPO v3 samples 40% context and 60% algorithm problems from 1,184 verified RL problems. GRPO v2's pool was 99% algorithmic.
4. **Same-basin model soup.** The final weights interpolate the SFT and GRPO checkpoints: `(1 − α) · SFT + α · GRPO`.

## 0.5B ladder

| Stage | SwiftEval pass@1 | SwiftEval pass@5 | SwiftEval compile | HumanEval-Swift pass@1 | HumanEval-Swift compile |
|---|---:|---:|---:|---:|---:|
| `Qwen2.5-Coder-0.5B-Instruct` (base) | 8.0% | — | 12.8% | 25.3% | 50.0% |
| SFT v1 (1,068 rows) | 8.0% | 8.0% | 13.6% | 30.4% | 63.9% |
| GRPO v1 (80 steps) | 8.0% | 8.0% | 13.6% | 30.4% | 67.7% |
| SFT v2 (1,975 rows, context splits) | 12.0% | 16.0% | 16.0% | 33.5% | 65.2% |
| GRPO v2 (80 steps, algorithm-heavy pool) | 6.4% | 8.0% | 18.4% | 39.2% | 73.4% |
| SFT v3 (5,367 rows) | 12.0% | 28.0% | 23.2% | 39.9% | 74.7% |
| GRPO v3 (100 steps, 40/60 pool) | 11.2% | 16.0% | 28.0% | 41.1% | 79.7% |
| Soup v3, α=0.50 | 8.8% | 16.0% | 22.4% | 36.7% | 73.4% |
| **Soup v3, α=0.35 (published)** | **15.2%** | **32.0%** | **31.2%** | **41.8%** | **75.9%** |
| MLX 8-bit of the release | 8.8% | 12.0% | 22.4% | 40.5% | 77.2% |
| MLX 4-bit of the release | 7.2% | 8.0% | 19.2% | 33.5% | 70.3% |

Published as [`DavidOrtegit123/SwiftCoder-0.5B-RLVR`](https://huggingface.co/DavidOrtegit123/SwiftCoder-0.5B-RLVR). The v1 and v2 stages used earlier data, but the overlap audit covered only v3.

## 1.5B and 3B

Both reuse the same v3 data and recipe, so the same overlap caveat applies.

| Stage | SwiftEval pass@1 | SwiftEval pass@5 | SwiftEval compile | HumanEval-Swift pass@1 | HumanEval-Swift compile |
|---|---:|---:|---:|---:|---:|
| `Qwen2.5-Coder-1.5B-Instruct` (base) | 7.2% | — | 7.2% | 40.5% | 69.6% |
| 1.5B SFT | 17.6% | 28.0% | 28.8% | 48.7% | 82.3% |
| 1.5B GRPO | 17.6% | 32.0% | 29.6% | 50.0% | 80.4% |
| 1.5B soup, α=0.20 | 17.6% | 28.0% | 27.2% | 51.9% | 81.0% |
| **1.5B soup, α=0.30 (published)** | **17.6%** | **20.0%** | **29.6%** | **55.1%** | **82.3%** |
| 1.5B soup, α=0.35 | 17.6% | 28.0% | 31.2% | 54.4% | 82.9% |
| 1.5B soup, α=0.50 | 16.0% | 20.0% | 30.4% | 51.9% | 77.2% |
| `Qwen2.5-Coder-3B-Instruct` (base) | 22.4% | 32.0% | 27.2% | 62.7% | 81.0% |
| 3B LoRA SFT | 21.6% | 32.0% | 24.8% | 68.4% | 91.1% |
| 3B LoRA GRPO | 28.0% | 44.0% | 34.4% | 69.0% | 89.2% |
| 3B soup, α=0.20 | 25.6% | 36.0% | 32.8% | 68.4% | 91.1% |
| 3B soup, α=0.30 | 28.8% | 40.0% | 34.4% | 70.9% | 92.4% |
| **3B soup, α=0.35** | **28.8%** | **40.0%** | **36.8%** | **71.5%** | **92.4%** |
| 3B soup, α=0.50 | 27.2% | 40.0% | 36.8% | 69.6% | 88.6% |

The 1.5B release is [`DavidOrtegit123/SwiftCoder-1.5B-RLVR`](https://huggingface.co/DavidOrtegit123/SwiftCoder-1.5B-RLVR). The 3B runs used rank-64 bf16 LoRA on all 252 linear layers and fit on a 22 GB L4. They are derived from `Qwen2.5-Coder-3B-Instruct` under the Qwen Research License, so their weights are not released. Only aggregate scores are reported.

## Stock reference models

Same harness and settings, no fine-tuning.

| Model | SwiftEval pass@1 | SwiftEval pass@5 | SwiftEval compile | HumanEval-Swift pass@1 | HumanEval-Swift compile |
|---|---:|---:|---:|---:|---:|
| `Qwen3-1.7B` (thinking off) | 11.2% | — | 15.2% | 40.5% | 67.7% |
| `Qwen3-4B` (thinking off) | 20.0% | 24.0% | 24.0% | 55.1% | 79.7% |
| `CodeLlama-7b-Instruct-hf` | 17.6% | 24.0% | 24.8% | 25.9% | 60.1% |
| `Qwen2.5-Coder-7B-Instruct` | 35.2% | 52.0% | 40.0% | 74.1% | 93.0% |

These give context only. Given the overlap, we make no claim that a fine-tuned model beats any of them.

## What we learned

- **Compilation improved the most, and most reliably.** At every size, the published or best soup compiles more often than its base on both benchmarks, by 9.6 to 25.9 points. On the 3B base, SwiftEval redeclaration errors fell from 28 to 3–6 after training. Round 4 later showed that compile gains carry over to public tasks better than correctness gains do.
- **A balanced RL pool may have helped.** GRPO v2's algorithm-heavy pool dropped SwiftEval pass@1 to 6.4%; GRPO v3's 40/60 pool held it at 11.2%. The SFT data also changed between v2 and v3, so this comparison cannot isolate the pool.
- **Soups helped, with a caveat.** At all three sizes the best soup used α between 0.30 and 0.35, and α=0.50 was worse. Because α was picked on the public benchmarks, the winning margins are optimistic.
- **The data pipeline had a blind spot.** N-gram, Jaccard and identifier screens missed translated and modified HumanEval tasks. Round 4 adds family-level splits, cross-model contract checks and a sealed half.

## Round 4: a private, calibrated measurement tier

Round 4 asked whether a smaller, cleaner SFT set could match the release when measured on tasks no model had seen. It built 200 contract-checked Swift task families: 40% algorithm functions, 30% functions over supplied context types, and 30% type targets such as small structs, classes, enums and extensions. They are split into a 100-family development half (`dev_cal`) and a 100-family sealed half that stays locked and unused.

**Construction.**
- DeepSeek authored each task, and it was kept only if every gate passed:
  - The reference passed twice.
  - A stub and a deliberately wrong implementation both failed.
  - A blind DeepSeek solve passed, along with two-way cross-tests.
  - A blind solve by a different model family, `gpt-oss-120b`, passed. This is evidence, not proof, that the task text specifies what the tests check.
  - Lint checks passed, and the task cleared duplicate screens against the public benchmarks, the DeepSeek part of the Round 3 data and every Round 4 training corpus. The screen against the full v3 corpus ran later (see Integrity).
- 912 attempts produced 240 retained tasks, including a discarded 40-task calibration pilot. Generation cost $0.73 in DeepSeek calls and $0.02 in OpenRouter calls.
- The pilot was set so that the stock model passes about 20%. Stock then scored 19.0% on the frozen development half.

**Protocol.** Two seeds (101 and 202), temperature 0.2, top-p 0.95, 1,024 new tokens, thinking off. Comparisons use a paired bootstrap over tasks (20,000 draws).

| Model on `dev_cal` (100 tasks × 2 seeds) | pass@1 | Compile |
|---|---:|---:|
| Stock `Qwen2.5-Coder-0.5B-Instruct` | 19.0% | 44.0% |
| Stock + full SFT on 187 verified rows | 39.5% | 71.0% |
| Same, context tokens weighted 1.5× | 39.0% | 73.0% |
| Published `SwiftCoder-0.5B-RLVR` | 41.5% | 80.5% |

| Comparison | Δ pass@1 | 95% CI |
|---|---:|---|
| 187-row SFT vs stock | +20.5 | +10.5 to +30.5 |
| 1.5× context weighting vs plain SFT | −0.5 | −4.5 to +3.5 |
| Release vs 187-row SFT | +2.0 | −8.0 to +12.0 |

**Transfer check.** Fixed in advance and run on public HumanEval-Swift with the same decoding:

| | Stock | 187-row SFT | Δ | 95% CI |
|---|---:|---:|---:|---|
| pass@1 | 25.6% | 27.8% | +2.2 | −3.8 to +8.2 |
| Compile | 56.3% | 68.4% | +12.1 | |

**Conclusions.**
- A small, clean SFT set doubles the stock score on the private tier.
- That gain mostly did not transfer. On public tasks, the upper end of the confidence interval (+8.2) is below the lower end on the tier (+10.5). Shared authorship is one plausible reason: DeepSeek wrote the tier tasks, and all trained models saw DeepSeek-written data. Difficulty, task mix and prompt format also differ, so the cause is not isolated. Compilation did transfer.
- The tier cannot separate the release from the 187-row model. HumanEval-Swift later did (see Round 5).
- No affordable next step could plausibly gain the roughly 10 points the tier can detect. Round 4 stopped there, and the release is unchanged.

**Integrity.** After the ladder was measured, all 200 frozen families were screened against the full v3 corpus. Nine development and 13 sealed families were flagged, all on prompt wording only. Reading the nine development flags found 8 false positives, 1 generic exercise and no substantive match; the sealed flags were counted, not read. Excluding the nine changes no conclusion: 187-row SFT vs stock is +18.7 (CI +8.2 to +29.1) on the remaining 91 tasks. The tasks stay private to protect the sealed half. The frozen manifest's SHA-256 is `a942039e7ee5b0936e323bddaeaa0aa2f5351468f3dd27dbaab3be8545539f15`.

Code: [`data_gen/round4_tier_spec.py`](data_gen/round4_tier_spec.py), [`data_gen/round4_tier_synth.py`](data_gen/round4_tier_synth.py), [`data_gen/round4_tier_split.py`](data_gen/round4_tier_split.py), [`eval/round4_tier_eval.py`](eval/round4_tier_eval.py), [`data_gen/round4_tier_v3_screen.py`](data_gen/round4_tier_v3_screen.py) and [`scripts/round4_public_transfer.py`](scripts/round4_public_transfer.py).

## Round 5: a clean retraining that did not replace the release

Round 5 asked whether a corrected trainer, cleaner data and longer compiler-reward RL could beat the 187-row model. The earlier trainer kept its weights in bf16, which rounded away many small updates. The corrected one keeps fp32 master weights.

**Recipe.** Full SFT of `Qwen2.5-Coder-0.5B-Instruct` on 835 compiler-verified rows (740 DeepSeek, 95 Exercism), 3 epochs at 2e-5. Then 180 GRPO steps on the matching problems at 3e-6, with 5 prompts × 8 samples per step. A first GRPO run at 1e-5 triggered its compile-rate stop rule at step 45 and was never scored. The final checkpoint was scored once.

**Goals, fixed before training.** The lower end of the 95% interval had to be above zero in both tests, and no private task type could drop by more than 10 points.

| Test | Round 5 | Reference | Δ pass@1 | 95% CI | Result |
|---|---:|---:|---:|---|---|
| `dev_cal`, vs 187-row SFT | 50.5% | 39.5% | +11.0 | +1.5 to +20.5 | Met |
| HumanEval-Swift, vs stock | 29.7% | 25.6% | +4.1 | −3.2 to +11.4 | Missed |

On `dev_cal`, Round 5 scored 9.0 points above the release (CI −2.0 to +19.5), which is within noise.

**Release check.** We then scored the release on HumanEval-Swift with the same settings. The main comparison, fixed before the result, was Round 5 against the release on the 120 tasks without a direct match in the v3 training data. The comparisons with stock and the 187-row model were added afterwards.

| HumanEval-Swift tasks | Stock | 187-row SFT | Round 5 | Release |
|---|---:|---:|---:|---:|
| **120, no direct match** | 24.6% | 27.1% | 29.6% | **41.7%** |
| 74, also excluding modified variants | 29.1% | 33.1% | 35.8% | **48.0%** |
| All 158 | 25.6% | 27.8% | 29.7% | **43.0%** |
| All 158, compile rate | 56.3% | 68.4% | 78.8% | 78.8% |

| Comparison on the 120 tasks | Δ pass@1 | 95% CI |
|---|---:|---|
| Round 5 vs release *(fixed in advance)* | −12.1 | −20.0 to −4.6 |
| Release vs stock | +17.1 | +10.0 to +24.6 |
| Release vs 187-row SFT | +14.6 | +7.5 to +21.7 |

**Conclusions.**
- The release beats stock on public tasks even without the known overlap. Undetected overlap, and a soup weight chosen on public benchmarks, may still flatter it.
- Round 5 does not replace the release. It compiles as often but solves fewer problems.
- A gain on the private tier did not predict the public ranking. DeepSeek wrote the tier and most Round 5 training rows, so the tier may reward a familiar style. A text-overlap check found no copied tasks, but it cannot detect shared style.
- The size and variety of the SFT data (5,367 rows against 835) is a likely reason for the gap. This was not tested.
- The SFT model was not scored on its own, so the effect of GRPO is unknown.

SwiftEval-25 was too small to separate the models: 8.0% for stock and Round 5, 10.0% for the release, with two samples per problem.

## Limits

- Every historical number comes from a single run: one greedy sample per HumanEval-Swift task and five samples per SwiftEval-25 task. Only the Round 4 and Round 5 results have confidence intervals.
- SwiftEval-25 has only 25 problems, so each problem is worth 4 points of pass@5, and up to 4 points of pass@1.
- Pretraining data for the base models cannot be screened, so their exposure to these benchmarks is unknown.
