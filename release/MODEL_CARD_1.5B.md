---
license: other
license_name: mixed-sources-see-model-card
license_link: https://huggingface.co/DavidOrtegit123/SwiftCoder-1.5B-RLVR#data-sources-and-licenses
base_model: Qwen/Qwen2.5-Coder-1.5B-Instruct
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
library_name: transformers
pipeline_tag: text-generation
---

# SwiftCoder-1.5B-RLVR (`Qwen2.5-Coder-1.5B-Instruct` → SFT + Stratified GRPO + Soup α=0.30)

A **1.54B-parameter** Swift code generation model trained via **compiler-verified 80/20 hybrid SFT**, **live Swift 6.4.3 compiler-in-the-loop GRPO (RLVR)**, and **same-basin Model Soup (`0.70 * SFT + 0.30 * GRPO`)**.

Part of the **SwiftCoder-RLVR** family alongside our sub-1B release [`DavidOrtegit123/SwiftCoder-0.5B-RLVR`](https://huggingface.co/DavidOrtegit123/SwiftCoder-0.5B-RLVR).

> **Benchmark overlap.** We used automated overlap checks during data preparation. They missed translated solutions and modified versions of HumanEval tasks. A later audit of the shared v3 supervised training data flagged direct matches to 38 of 158 HumanEval-Swift tasks, including six flagged only on uncertain evidence. Counting modified variants raises the total to 84. Other overlaps may remain. The full-set pass and compile rates are historical measurements. They cannot establish how much the models improved on unseen tasks. We also compared candidate checkpoints using public benchmark results. See the [appendix](#appendix-humaneval-swift-overlap-audit) for task numbers and definitions.

**1.5B checkpoint.** The release passed 87 of 158 tasks (55.1%). It passed 63 of 120 (52.5%) after excluding direct matches and 44 of 74 (59.5%) after also excluding modified variants. These retrospective subsets differ in difficulty and may contain additional overlaps. Public benchmark scores informed the choice of mixture weight. We lack the per-task base results needed for a matched comparison on either subset.

The tables below record historical measurements on the public **MacPaw SwiftEval-25** and **MultiPL-E `humaneval-swift`** benchmarks. They are not claims of independent held-out gains or of superiority over larger models.

---

## Historical Benchmark Results (`Swift 6.4.3`, `-swift-version 5 -Onone`)

Scored with Swift `6.4.3` on Google Colab, which used the Linux-local runner in `eval/sandbox.py`. That runner applies process limits but not the Docker sandbox's network isolation or read-only root. Prompting used no in-context examples (zero-shot prompting protocol). Full-set results only, including compile rates. HumanEval-Swift overlaps the v3 training data (see the overlap note above), and SwiftEval-25 overlap has not been audited to the same standard. Parenthesized differences are full-set historical differences from the base row. They do not estimate improvement on unseen tasks. The mixture-weight rows below are the sweep that selected the released α, so the released row is optimistic against the others.

| Model / Stage | Params | SwiftEval-25 pass@1 | SwiftEval-25 pass@5 | SwiftEval-25 compile | HumanEval-Swift pass@1 | HumanEval-Swift compile |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen/Qwen2.5-Coder-1.5B-Instruct` *(base)* | 1.5B | 7.2% | — | 7.2% | 40.5% | 69.6% |
| `+ Full bf16 SFT` (`5,367` verified, ep 2 best) | 1.5B | 17.6% (`+10.4`) | 28.0% | 28.8% (`+21.6`) | 48.7% (`+8.2`) | 82.3% (`+12.7`) |
| `+ 40/60 Stratified GRPO` (`100` steps, `4,000` rollouts) | 1.5B | 17.6% (`+10.4`) | **32.0%** | 29.6% (`+22.4`) | 50.0% (`+9.5`) | 80.4% (`+10.8`) |
| `+ Soup(SFT, GRPO, α=0.20)` | 1.5B | 17.6% (`+10.4`) | 28.0% | 27.2% (`+20.0`) | 51.9% (`+11.4`) | 81.0% (`+11.4`) |
| **`+ Soup(SFT, GRPO, α=0.30)` *(this repo)*** | **1.5B** | **17.6%** (`+10.4`) | 20.0% | **29.6%** (`+22.4`) | **55.1%** (`+14.6`) | **82.3%** (`+12.7`) |
| `+ Soup(SFT, GRPO, α=0.35)` *(balanced alt)* | 1.5B | 17.6% (`+10.4`) | 28.0% | **31.2%** (`+24.0`) | 54.4% (`+13.9`) | **82.9%** (`+13.3`) |
| `+ Soup(SFT, GRPO, α=0.50)` | 1.5B | 16.0% (`+8.8`) | 20.0% | 30.4% (`+23.2`) | 51.9% (`+11.4`) | 77.2% (`+7.6`) |
| *Sister: [`SwiftCoder-0.5B-RLVR`](https://huggingface.co/DavidOrtegit123/SwiftCoder-0.5B-RLVR)* | *0.5B* | *15.2%* | *32.0%* | *31.2%* | *41.8%* | *75.9%* |
| *Ref: `Qwen/Qwen3-1.7B` (`off`)* | *1.7B* | *11.2%* | — | *15.2%* | *40.5%* | *67.7%* |
| *Ref: `codellama/CodeLlama-7b-Instruct-hf`* | *7B (`4.6×`)* | *17.6%* | *24.0%* | *24.8%* | *25.9%* | *60.1%* |
| *Ref: `Qwen/Qwen3-4B` (`off`)* | *4B (`2.6×`)* | *20.0%* | *24.0%* | *24.0%* | *55.1%* | *79.7%* |
| *Ref: `Qwen/Qwen2.5-Coder-3B-Instruct`* | *3B (`2×`)* | *22.4%* | *32.0%* | *27.2%* | *62.7%* | *81.0%* |
| *Ref: `Qwen/Qwen2.5-Coder-7B-Instruct`* | *7B (`4.6×`)* | *35.2%* | *52.0%* | *40.0%* | *74.1%* | *93.0%* |

### Highlights (historical full-set measurements)
- **Mixture-weight sweep:** The released `α=0.30` row scored `55.1%` HumanEval-Swift `pass@1` (87/158), against `48.7%` for SFT and `50.0%` for GRPO. We picked `α` by ranking candidates on SwiftEval plus HumanEval pass@1, with further public metrics as tiebreakers, so this gap is optimistic. `α=0.50` scored lower.
- **SwiftEval-25 (`n=5`, `temp=0.2`):** `17.6%` `pass@1` and `29.6%` compile rate, (base model: `7.2%` `pass@1`, `7.2%` compile).
- **MultiPL-E `humaneval-swift` (`n=1`, greedy):** `55.1%` `pass@1` and `82.3%` compile rate, (base model: `40.5%` `pass@1`, `69.6%` compile). These rates include the overlapping tasks listed in the appendix. Reference models in the table are for context, and the card does not claim a ranking against them.

---

## Training Method

### 1. 80/20 Hybrid Compiler-Verified Dataset (`5,367` SFT train / `237` val / `1,184` RLVR problems)
- Reused the exact Round 3 Swift 6.4 verified corpus (`$0` additional data-generation cost):
  - **~80% open-source Swift corpora** (`OpenCoder-LLM/opc-sft-stage1/2`, `Magicoder-OSS/Evol-Instruct`, `Evol-Instruct-Code-80k`, `mbpp-swift`) filtered for Apple-only imports, automated overlap checks (which missed some HumanEval translations and variants; see the overlap note) and `swiftc` verification, plus `536` deterministic protocol/enum context-split rows.
  - **~20% targeted unit-test-verified Swift tasks** (`794` Docker `swift:6.4` executed tasks: `303` context/protocol/generic/`Codable`/`@propertyWrapper`/concurrency tasks + `491` algorithmic/Swift-typing tasks with exact-line compiler/assertion self-repair).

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

### 2. Full `bf16` SFT
- Full-parameter `bf16` fine-tuning on `Qwen/Qwen2.5-Coder-1.5B-Instruct` with assistant-only loss masking, `lr=1.5e-5` cosine schedule, effective batch size `32`, 3 epochs (best checkpoint selected by validation loss `0.3590` at epoch 2).

### 3. Balanced Stratified GRPO (Compiler-in-the-Loop RLVR)
- `100` steps × `5` prompts/step × `G=8` rollouts (`4,000` live Swift 6.4.3 compiler + unit-test rollouts), `lr=8e-6`, `kl_beta=0.02`, `ppo_epochs=2`, CPU-offloaded frozen reference model (`--offload-ref auto`).
- **Stratified `40/60` sampling:** Every step draws 2 context-given protocol/type tasks (`ctx=303`) and 3 algorithmic tasks (`algo=881`) from shuffled without-replacement queues.
- **Reward function:** `+1.0` compiles & passes all unit tests, `+0.15` compiles only, `0.0` compile error, `-0.15` empty/missing code, `-0.25` redeclaring pre-existing context types.

### 4. Same-Basin Model Soup (`α = 0.30`)
- Exact float32→bf16 weight interpolation `0.70 * SFT + 0.30 * GRPO`, selected from a sweep of `α ∈ {0.20, 0.30, 0.35, 0.50}` ranked on the public SwiftEval and HumanEval-Swift results.

---

## Quick Usage

> **Loading fix, December 2026.** Earlier copies of this repository were saved in a config format that `transformers` 4.x misreads. It silently used the wrong position setting (`rope_theta` 10,000 instead of 1,000,000), which degrades the output, and the tokenizer could fail to load. If you use 4.x, download `config.json` and `tokenizer_config.json` again. The weights have not changed. We checked that both files load correctly with 4.57.1 and 5.27.0. The same fix was tested with full generation on the 0.5B model.

### Python (`transformers`)
```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "DavidOrtegit123/SwiftCoder-1.5B-RLVR"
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
mlx_lm.generate --model DavidOrtegit123/SwiftCoder-1.5B-RLVR \
  --system-prompt "You are an expert Swift programmer." --max-tokens 512 \
  --prompt "Write a Swift function that validates balanced brackets (), [], {}."
```

---

## Scope & Limitations
- Specialized for **standard library + Linux Foundation Swift** (algorithms, data structures, protocols, generics, `Codable`, `Error`, `@propertyWrapper`, `NSLock`/`DispatchQueue`). Apple-proprietary UI frameworks (`SwiftUI`, `UIKit`, `AppKit`, `Combine`) were excluded during verification.
- Always compile and test generated Swift code before shipping to production.

## License & Attribution
- Derived from [`Qwen/Qwen2.5-Coder-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct) under the **Apache 2.0** license. The training data has its own licenses, one of them non-commercial. See [Data sources and licenses](#data-sources-and-licenses).
- Source code, eval harness, and full ablation logs: [SwiftFineTunedModelv1](https://github.com/DavidOrtegit123/SwiftFineTunedModelv1).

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
