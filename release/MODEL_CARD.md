---
license: other
license_name: mixed-sources-see-model-card
license_link: https://huggingface.co/DavidOrtegit123/SwiftCoder-0.5B-RLVR#data-sources-and-licenses
base_model: Qwen/Qwen2.5-Coder-0.5B-Instruct
language:
- en
tags:
- swift
- code
- code-generation
- qwen2
- sft
- grpo
- rlvr
- model-soup
- sub-1b
library_name: transformers
pipeline_tag: text-generation
---

# SwiftCoder-0.5B-RLVR (`Qwen2.5-Coder-0.5B-Instruct` → SFT v3 + Stratified GRPO v3 + Soup α=0.35)

A **494M-parameter (`0.5B`)** Swift code generation model trained via **compiler-verified 80/20 hybrid SFT**, **live Swift 6.4.3 compiler-in-the-loop GRPO (RLVR)**, and **same-basin Model Soup (`0.65 * SFT v3 + 0.35 * GRPO v3`)**.

> **Benchmark overlap.** We used automated overlap checks during data preparation. They missed translated solutions and modified versions of HumanEval tasks. A later audit of the shared v3 supervised training data flagged direct matches to 38 of 158 HumanEval-Swift tasks, including six flagged only on uncertain evidence. Counting modified variants raises the total to 84. Other overlaps may remain. The full-set pass and compile rates are historical measurements. They cannot establish how much the models improved on unseen tasks. We also compared candidate checkpoints using public benchmark results. See the [appendix](#appendix-humaneval-swift-overlap-audit) for task numbers and definitions.

**0.5B checkpoint.** The bf16 release passed 66 of 158 tasks (41.8%) in the historical greedy run. In December 2026 we scored it again next to the base model with identical settings. On the 120 tasks without a direct match in its training data it scored 41.7% against 24.6%: **+17.1 points, 95% CI +10.0 to +24.6**. Two things may make that gain look larger than it is: the audit can miss overlap, and the release was chosen using public benchmark results. See [the matched comparison](#matched-comparison-with-the-base-model-december-2026).

Apart from the matched comparison, the tables below record historical measurements on the public **MacPaw SwiftEval-25** and **MultiPL-E `humaneval-swift`** benchmarks. They are not claims of independent held-out gains or of superiority over larger models.

---

## Matched Comparison with the Base Model (December 2026)

| HumanEval-Swift tasks | Base model | This model | Difference | 95% CI |
|---|---:|---:|---:|---|
| **120, no direct match in training** | 24.6% | **41.7%** | **+17.1** | +10.0 to +24.6 |
| 74, also excluding modified variants | 29.1% | 48.0% | +18.9 | +9.5 to +29.1 |
| All 158 | 25.6% | 43.0% | +17.4 | +10.8 to +24.1 |

Both models answered every task twice (seeds 101 and 202, temperature 0.2, top-p 0.95, `bf16`) and were scored in the same Docker `swift:6.4` image with no network. Intervals come from a paired bootstrap over tasks. On all 158 tasks, 78.8% of the release's answers compiled, against 56.3% for the base model.

- **The overlap lists are a lower bound.** Undetected overlap could still raise the release's score on the filtered tasks. The 120 tasks also include task 118, which appeared in the validation split.
- **The release was selected on public benchmarks.** Its soup weight was chosen by comparing scores that included HumanEval-Swift, so the gain is probably somewhat optimistic.
- **This comparison was not planned in advance.** It came out of a check of the release against a newer model.
- **A smaller, cleaner training set did not match it.** A later 0.5B experiment with 835 rows scored 29.6% on the same 120 tasks, 12.1 points below this model (95% CI 4.6 to 20.0 points below).

---

## Historical Benchmark Results (`Swift 6.4.3`, `-swift-version 5 -Onone`)

Scored with Swift `6.4.3` on Google Colab, which used the Linux-local runner in `eval/sandbox.py`. That runner applies process limits but not the Docker sandbox's network isolation or read-only root. Prompting used no in-context examples (zero-shot prompting protocol). Full-set results only, including compile rates. HumanEval-Swift overlaps the v3 training data (see the overlap note above), and SwiftEval-25 overlap has not been audited to the same standard. Parenthesized differences are full-set historical differences from the base row. They do not estimate improvement on unseen tasks.

| Model / Stage | Params | SwiftEval-25 pass@1 | SwiftEval-25 pass@5 | SwiftEval-25 compile | HumanEval-Swift pass@1 | HumanEval-Swift compile |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen/Qwen3.5-0.8B` *(baseline, `off`)* | 0.8B | 0.0% | — | 4.0% | 9.5% | 38.6% |
| `Qwen/Qwen3-0.6B` *(baseline, `off`)* | 0.6B | 0.0% | — | 7.2% | 13.9% | 40.5% |
| `Qwen/Qwen3-0.6B` *(baseline, `on`)* | 0.6B | 3.2% | — | 5.6% | 13.9% | 22.1% |
| `Qwen/Qwen2.5-Coder-0.5B-Instruct` *(base)* | 0.5B | 8.0% | — | 12.8% | 25.3% | 50.0% |
| `+ SFT v1` (`1,068` verified) | 0.5B | 8.0% | 8.0% | 13.6% | 30.4% (`+5.1`) | 63.9% (`+13.9`) |
| `+ SFT v2` (`1,975` verified, context-split) | 0.5B | 12.0% | 16.0% | 16.0% | 33.5% (`+8.2`) | 65.2% (`+15.2`) |
| `+ GRPO v2` *(unbalanced RL)* | 0.5B | 6.4% | 8.0% | 18.4% | 39.2% (`+13.9`) | 73.4% (`+23.4`) |
| `+ SFT v3` (`5,367` 80/20 hybrid) | 0.5B | 12.0% | 28.0% | 23.2% | 39.9% (`+14.6`) | 74.7% (`+24.7`) |
| `+ GRPO v3` (`100` steps, `40/60` RLVR) | 0.5B | 11.2% | 16.0% | 28.0% | 41.1% (`+15.8`) | **79.7%** (`+29.7`) |
| **`+ Soup(SFT v3, GRPO v3, α=0.35)` *(this model)*** | **0.5B** | **15.2%** (`+7.2`) | **32.0%** (`8/25`) | **31.2%** (`+18.4`) | **41.8%** (`+16.5`) | **75.9%** (`+25.9`) |
| *Ref: `Qwen/Qwen2.5-Coder-1.5B-Instruct`* | *1.5B (3×)* | *7.2%* | — | *7.2%* | *40.5%* | *69.6%* |
| *Ref: `Qwen/Qwen3-1.7B` (`off`)* | *1.7B (3.4×)* | *11.2%* | — | *15.2%* | *40.5%* | *67.7%* |
| *Ref: `codellama/CodeLlama-7b-Instruct-hf`* | *7B (14×)* | *17.6%* | *24.0%* | *24.8%* | *25.9%* | *60.1%* |
| *Ref: `Qwen/Qwen3-4B` (`off`)* | *4B (8×)* | *20.0%* | *24.0%* | *24.0%* | *55.1%* | *79.7%* |
| *Ref: `Qwen/Qwen2.5-Coder-3B-Instruct`* | *3B (6×)* | *22.4%* | *32.0%* | *27.2%* | *62.7%* | *81.0%* |
| *Ref: `Qwen/Qwen2.5-Coder-7B-Instruct`* | *7B (14×)* | *35.2%* | *52.0%* | *40.0%* | *74.1%* | *93.0%* |
| *Sister: [`SwiftCoder-1.5B-RLVR`](https://huggingface.co/DavidOrtegit123/SwiftCoder-1.5B-RLVR)* | *1.5B* | *17.6%* | *20.0%* | *29.6%* | *55.1%* | *82.3%* |

### Highlights (historical full-set measurements)
- **SwiftEval-25 (`n=5`, `temp=0.2`):** `15.2%` `pass@1`, `32.0%` `pass@5` (`8/25`) and `31.2%` compile rate, (base model: `8.0%` `pass@1`, `12.8%` compile). Reference models appear in the table for context. Candidate checkpoints were compared on these public results.
- **MultiPL-E `humaneval-swift` (`n=1`, greedy):** `41.8%` `pass@1` (66/158) and `75.9%` compile rate. These rates include the overlapping tasks listed in the appendix.
- **Compact & fast:** `988 MB` in `bf16`, `523 MB` in MLX 8-bit, `276 MB` in MLX 4-bit. The 8-bit version ran at about 160 tok/s in our Apple Silicon benchmark runs.
- **Larger sibling:** [`DavidOrtegit123/SwiftCoder-1.5B-RLVR`](https://huggingface.co/DavidOrtegit123/SwiftCoder-1.5B-RLVR) (`55.1%` HumanEval-Swift and `82.3%` compile on the full set, historical, with the same overlap caveat).

## Quantization Sensitivity (Apple Silicon MLX)

Because a `0.5B` model is already under `1 GB` in full `bf16`, we ran `8-bit` and `4-bit` MLX quantizations on both public benchmarks. The MLX rows were scored locally in Docker `swift:6.4` (Swift `6.4.2`, no network); the `bf16` row comes from the Colab run above (Swift `6.4.3`). These are historical full-set measurements with the same overlap caveat. Differences of a task or two are within noise.

| Format | Disk Size | SwiftEval-25 pass@1 | SwiftEval-25 compile | HumanEval-Swift pass@1 | HumanEval-Swift compile | Recommendation |
|---|---:|---:|---:|---:|---:|---|
| **`bf16` (this repo)** | `988 MB` | **15.2%** (`32.0%` pass@5) | **31.2%** | **41.8%** | **75.9%** | Reference format, and the only one in this repo |
| **`MLX 8-bit`** (`8.5 bpw`) | `523 MB` | 8.8% (`12.0%` pass@5) | 22.4% | **40.5%** | **77.2%** | Smaller; scored lower on SwiftEval-25 and similar on HumanEval-Swift |
| **`MLX 4-bit`** (`4.5 bpw`) | `276 MB` | 7.2% (`8.0%` pass@5) | 19.2% | 33.5% | 70.3% | Smallest; scored lower on both benchmarks |

---

## Training Method

### 1. 80/20 Hybrid Compiler-Verified Dataset (`5,367` SFT train / `237` val / `1,184` RLVR problems)
- **~80% Free Open-Source Swift Corpora (Swift 6.4 `swiftc -typecheck` verified):**
  - Filtered from `OpenCoder-LLM/opc-sft-stage1`, `OpenCoder-LLM/opc-sft-stage2`, `ise-uiuc/Magicoder-OSS-Instruct-75K`, `ise-uiuc/Magicoder-Evol-Instruct-110K`, and `nickrosh/Evol-Instruct-Code-80k-v1` (Apple-only frameworks removed; every file verified with `swiftc`).
  - **Deterministic context splitting (`536` weighted rows):** Automatically splits multi-declaration compiling Swift files into pre-existing `protocol`/`enum`/`typealias` context + target implementation without redeclaration (SwiftEval `redeclaration` errors fell from 46 of 125 answers in SFT v1 to 4 in SFT v2 and 8 in SFT v3).
  - **`nuprl/MultiPL-E` `mbpp-swift` (`390` unit-test RL problems, also used for `542` SFT rows):** Verified solutions via open teacher `Qwen/Qwen2.5-Coder-7B-Instruct`.
- **~20% Targeted Unit-Test-Verified Swift Gold (`794` tasks, Docker `swift:6.4` executed):**
  - `303` context-given protocol/generic/`indirect enum`/`Codable`/`@propertyWrapper`/`Error`/concurrency/mini-system tasks (`deepseek-v4-pro`, thinking disabled) with anti-redeclaration verification + exact-line compiler/assertion self-repair.
  - `491` medium/hard algorithmic & Swift type-safety tasks (`deepseek-flash`, thinking disabled) with 6–12 edge-case `assert(...)` checks each.
- **Overlap checks:** Candidates were screened with automated 6-gram overlap, Jaccard similarity and declaration identifier matching against the SwiftEval and HumanEval-Swift problems. A later audit found that these checks missed translated solutions and modified versions of HumanEval tasks (see the overlap note and appendix).

### Data sources and licenses

Rows are SFT training rows, including repeated rows used as weights. Licenses are the ones each dataset states on its own page.

| Source | SFT rows | Stated license |
|---|---:|---|
| `OpenCoder-LLM/opc-sft-stage1` (real-user and Infinity-Instruct subsets) | 1,637 | MIT |
| `OpenCoder-LLM/opc-sft-stage2` (Evol and McEval subsets) | 357 | MIT |
| `ise-uiuc/Magicoder-OSS-Instruct-75K` | 1,041 | MIT |
| `ise-uiuc/Magicoder-Evol-Instruct-110K` | 177 | Apache 2.0 |
| `nickrosh/Evol-Instruct-Code-80k-v1` | 34 | **CC BY-NC-SA 4.0 (non-commercial)** |
| `nuprl/MultiPL-E` `mbpp-swift`, solved by `Qwen2.5-Coder-7B-Instruct` | 542 | MIT |
| DeepSeek-written tasks and solutions | 1,043 | Generated for this project |
| Context splits made from collected Swift rows | 536 | Follows the source row |

- **Some of this data was written by OpenAI models.** Magicoder-OSS states that it was generated with GPT-3.5, and the dataset behind Magicoder-Evol with GPT-4. The OpenCoder real-user subset draws on shared GPT conversations. OpenAI's terms may apply to that data.
- **Upstream licenses can differ.** For example, Infinity-Instruct itself is listed as CC BY-SA 4.0.
- **Before commercial use,** review these sources yourself. The license label on this repository is `other` because no single license covers everything: the base model is Apache 2.0, and the training data mixes the licenses above. Until December 21, 2026 the label was Apache 2.0. The weights have not changed.

### 2. Full `bf16` SFT v3
- Full-parameter `bf16` fine-tuning on `Qwen/Qwen2.5-Coder-0.5B-Instruct` with assistant-only loss masking, `lr=2e-5` cosine schedule, effective batch size `32`, 3 epochs (best checkpoint selected by validation loss `0.4538` at epoch 2).

### 3. Balanced Stratified GRPO v3 (Compiler-in-the-Loop RLVR)
- `100` steps × `5` prompts/step × `G=8` rollouts (`4,000` live Swift 6.4.3 compiler + unit-test rollouts), `lr=1e-5`, `kl_beta=0.02`, `ppo_epochs=2`.
- **Stratified `40/60` sampling:** Every step draws 2 context-given protocol/type tasks (`ctx=303`) and 3 algorithmic tasks (`algo=881`) from shuffled without-replacement queues.
- **Reward function:** `+1.0` compiles & passes all unit tests, `+0.15` compiles only, `0.0` compile error, `-0.15` empty/missing code, `-0.25` redeclaring pre-existing context types.

### 4. Same-Basin Model Soup (`α = 0.35`)
- Linear weight interpolation `0.65 * SFT_v3 + 0.35 * GRPO_v3` was chosen from a sweep scored on the public benchmarks. It scored `32.0%` `pass@5` (SFT v3: `28.0%`) and `15.2%` SwiftEval `pass@1`, with `41.8%` HumanEval-Swift `pass@1` (historical full-set results).

---

## Quick Usage

> **Loading fix, December 2026.** Earlier copies of this repository were saved in a config format that `transformers` 4.x misreads. It silently used the wrong position setting (`rope_theta` 10,000 instead of 1,000,000), which degrades the output, and the tokenizer could fail to load. If you use 4.x, download `config.json` and `tokenizer_config.json` again. The weights have not changed. Checked with 4.57.1 and 5.27.0, which now give the same answer to the example below.

### Python (`transformers`)
```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "DavidOrtegit123/SwiftCoder-0.5B-RLVR"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")

messages = [
    {"role": "system", "content": "You are an expert Swift programmer."},
    {"role": "user", "content": "Write a generic RingBuffer<Element> struct in Swift with enqueue, dequeue, and peek."},
]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=512, do_sample=False)
print(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

### Apple Silicon (`mlx-lm`)
```bash
pip install mlx-lm
# Full bf16 (988 MB):
mlx_lm.generate --model DavidOrtegit123/SwiftCoder-0.5B-RLVR \
  --system-prompt "You are an expert Swift programmer." --max-tokens 512 \
  --prompt "Write a Swift function that validates balanced brackets (), [], {}."
```

---

## Scope & Limitations
- Specialized for **standard library + Linux Foundation Swift** (algorithms, data structures, protocols, generics, `Codable`, `Error`, `@propertyWrapper`, `NSLock`/`DispatchQueue`). Apple-proprietary UI frameworks (`SwiftUI`, `UIKit`, `AppKit`, `Combine`) were intentionally excluded during verification.
- At `0.5B` parameters, complex multi-file architectures or obscure framework APIs remain better suited to larger models.
- Always compile and test generated Swift code before shipping to production.

## License & Attribution
- Derived from [`Qwen/Qwen2.5-Coder-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct) under the **Apache 2.0** license. The training data has its own licenses, one of them non-commercial. See [Data sources and licenses](#data-sources-and-licenses).
- Source code, eval harness, and ablation logs: [SwiftFineTunedModelv1](https://github.com/DavidOrtegit123/SwiftFineTunedModelv1).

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
