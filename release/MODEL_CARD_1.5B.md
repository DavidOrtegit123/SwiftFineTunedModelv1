---
license: apache-2.0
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

On held-out Swift benchmarks (**MacPaw SwiftEval-25** and **MultiPL-E `humaneval-swift`**), `SwiftCoder-1.5B-RLVR` lifts `Qwen2.5-Coder-1.5B-Instruct` by **2.44× on SwiftEval-25 (`7.2% → 17.6%`, `4.1×` compile)** and **`+14.6 pp` on HumanEval-Swift (`40.5% → 55.1%`)** — **tying `Qwen3-4B` (`2.6×` larger)** on HumanEval-Swift, **beating both `Qwen3-4B` and `Qwen2.5-Coder-3B-Instruct`** on compile rate across both benchmarks, and **outperforming `CodeLlama-7b-Instruct` (`4.6×` larger)** by **`+29.2 pp`** on HumanEval-Swift.

---

## Benchmark Results (`Swift 6.4.3`, `-swift-version 5 -Onone`)

Evaluated strictly zero-shot in disposable `--network none` Swift `6.4.3` sandboxes. All training data passed automated n-gram, Jaccard, and identifier deduplication (`HeldOutDedup`) against every held-out prompt.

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
| *Ref: `Qwen/Qwen3-4B` (`off`)* | *4B (`2.6×`)* | *20.0%* | *24.0%* | *24.0%* | *55.1%* | *79.8%* |
| *Ref: `Qwen/Qwen2.5-Coder-3B-Instruct`* | *3B (`2×`)* | *22.4%* | *32.0%* | *27.2%* | *62.7%* | *81.0%* |
| *Ref: `Qwen/Qwen2.5-Coder-7B-Instruct`* | *7B (`4.6×`)* | *35.2%* | *52.0%* | *40.0%* | *74.1%* | *93.0%* |

### Highlights
- **Reproducible Model Soup sweet spot (`α ∈ [0.30, 0.35]`):** Mirroring our `0.5B` result, linear weight interpolation `0.70 * SFT + 0.30 * GRPO` outperforms **both** parents dramatically — jumping **`+6.4 pp` above SFT** (`48.7%`) and **`+5.1 pp` above GRPO** (`50.0%`) on HumanEval-Swift (`55.1%`) while `α=0.50` regresses.
- **SwiftEval-25 (`n=5`, `temp=0.2`):** **`17.6%` `pass@1`** (`2.44×` base `1.5B`) and **`29.6%` compile rate** (`4.1×` base `1.5B`, exceeding both `Qwen3-4B` `24.0%` and `Qwen2.5-Coder-3B-Instruct` `27.2%`).
- **MultiPL-E `humaneval-swift` (`n=1`, greedy):** **`55.1%` `pass@1`** (`+14.6 pp` over base `1.5B`, tying `Qwen3-4B` and beating `CodeLlama-7B-Instruct` by `+29.2 pp`) and **`82.3%` compile rate** (`+12.7 pp` over base, beating both `Qwen3-4B` and `Qwen2.5-Coder-3B-Instruct`).

---

## Training Method

### 1. 80/20 Hybrid Compiler-Verified Dataset (`5,367` SFT train / `237` val / `1,184` RLVR problems)
- Reused the exact Round 3 Swift 6.4 verified corpus (`$0` additional data-generation cost):
  - **~80% open-source Swift corpora** (`OpenCoder-LLM/opc-sft-stage1/2`, `Magicoder-OSS/Evol-Instruct`, `Evol-Instruct-Code-80k`, `mbpp-swift`) filtered for Apple-only imports + `HeldOutDedup` + `swiftc` verification + `536` deterministic protocol/enum context-split rows.
  - **~20% targeted unit-test-verified Swift tasks** (`794` Docker `swift:6.4` executed tasks: `303` context/protocol/generic/`Codable`/`@propertyWrapper`/concurrency tasks + `491` algorithmic/Swift-typing tasks with exact-line compiler/assertion self-repair).

### 2. Full `bf16` SFT
- Full-parameter `bf16` fine-tuning on `Qwen/Qwen2.5-Coder-1.5B-Instruct` with assistant-only loss masking, `lr=1.5e-5` cosine schedule, effective batch size `32`, 3 epochs (best checkpoint selected by validation loss `0.3590` at epoch 2).

### 3. Balanced Stratified GRPO (Compiler-in-the-Loop RLVR)
- `100` steps × `5` prompts/step × `G=8` rollouts (`4,000` live Swift 6.4.3 compiler + unit-test rollouts), `lr=8e-6`, `kl_beta=0.02`, `ppo_epochs=2`, CPU-offloaded frozen reference model (`--offload-ref auto`).
- **Stratified `40/60` sampling:** Every step draws 2 context-given protocol/type tasks (`ctx=303`) and 3 algorithmic tasks (`algo=881`) from shuffled without-replacement queues.
- **Reward function:** `+1.0` compiles & passes all unit tests, `+0.15` compiles only, `0.0` compile error, `-0.15` empty/missing code, `-0.25` redeclaring pre-existing context types.

### 4. Same-Basin Model Soup (`α = 0.30`)
- Exact float32→bf16 weight interpolation `0.70 * SFT + 0.30 * GRPO`, selected across an automated sweep of `α ∈ {0.20, 0.30, 0.35, 0.50}`.

---

## Quick Usage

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
  --prompt "Write a Swift function that validates balanced brackets (), [], {}."
```

---

## Scope & Limitations
- Specialized for **standard library + Linux Foundation Swift** (algorithms, data structures, protocols, generics, `Codable`, `Error`, `@propertyWrapper`, `NSLock`/`DispatchQueue`). Apple-proprietary UI frameworks (`SwiftUI`, `UIKit`, `AppKit`, `Combine`) were excluded during verification.
- Always compile and test generated Swift code before shipping to production.

## License & Attribution
- Derived from [`Qwen/Qwen2.5-Coder-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct) under the **Apache 2.0** license.
- Source code, eval harness, and full ablation logs: [SwiftFineTunedModelv1](https://github.com/DavidOrtegit123/SwiftFineTunedModelv1).
