"""Round 4 0.5B engineering smoke profile: precision, resume, GRPO `step_kl` and soup mechanics on one Colab GPU.

**Engineering benchmark only, never an efficacy result.** The run trains throwaway checkpoints on a tiny inline toy
set and never reads `data/eval/*`, split manifests or Round 4 families. It never scores a benchmark. Its checkpoints
are engineering artifacts: never publish them, evaluate them or use them as parents.

Data provenance: the toy prompts and `assert` tests below are fixed fixtures. The SFT targets are the base model's
own greedy completions (no hand-written solutions). GRPO rewards come from the Swift compiler and tests
(`colab_phase3_grpo.score_rollout`, per-rollout secret marker), or from a deterministic mock under `--cpu-dry-run`.

Everything runs in-process on the training scripts' own helpers (`bf16_optim`, `colab_phase2_sft`,
`colab_phase3_grpo`, `train_state`, `colab_soup_sweep`), so the profiled code is the code a real run uses:

1. Environment probe: GPU, VRAM, CUDA/torch/transformers, `swift --version`, bf16, `resolve_precision("auto")`.
2. SFT per precision (default `fp32_master_bf16,bf16_kahan`): N steps, sec/step, tokens/s, peak VRAM, fused
   AdamW, loss and gradient norms finite, the realised fp32 master update (share of elements moved, overall and in
   RMSNorm weights, norm), and a resume check: save at step k with `train_state`, rebuild model and optimizer,
   reload, replay step k+1 and compare with the uninterrupted run (Kahan `master_lo` int16, fp32 `step`).
3. GRPO on the saved `fp32_master_bf16` SFT checkpoint: `--loss-agg token`, clip-high 0.28, dynamic sampling,
   `--kl-guard-mode old_policy` with a non-blocking `--grpo-max-kl` (default 10.0) for telemetry. Per step:
   `step_kl`, reference KL, active groups, reward std, generation / compile / scoring / log-prob / update
   latencies and peak VRAM. Summary percentiles of `step_kl` and a data-driven `--max-kl` suggestion.
4. Saved GRPO checkpoint reload (bf16 weights equal the training weights cast to bf16), then the soup check:
   `colab_soup_sweep.load_parent_sources(--fp32-parents auto)` + `interpolate_into(stats=True)` against bf16
   parents, reporting `soup_bf16_cast` for each alpha.

    python3 -u scripts/colab_r4_smoke_profile.py --output-dir /content/r4_smoke_profile --backup-dir /content/drive/...
    python3 scripts/colab_r4_smoke_profile.py --cpu-dry-run --output-dir /tmp/r4_dry   # offline, tiny random model
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

REPORT_FILE = "smoke_profile_report.json"
REPORT_VERSION = "r4-smoke-profile-v1"
DEFAULT_MODEL = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
DRY_RUN_TOKENIZER = REPO_DIR / "checkpoints/release/bf16"
GRPO_PRECISION = "fp32_master_bf16"
SOUP_ALPHAS = (0.20, 0.35, 0.50)
FLAGGED_LOOSE_MAX_KL = 0.15  # the v3 default, flagged as loose for per-step old_policy KL

# ---------------------------------------------------------------- toy data (fixtures, never training supply)

SYSTEM_PROMPT = "You are an expert Swift programmer."
# (entry declaration, task, context, assert tests). Names were chosen to stay clear of every held-out task;
# tests/test_colab_r4_smoke_profile.py checks the set with data_gen.dedup.HeldOutDedup.
TOY_TASKS: tuple[tuple[str, str, str, str], ...] = (
    ("func sumOfThree(_ a: Int, _ b: Int, _ c: Int) -> Int",
     "Return the sum of three integers.", "",
     "assert(sumOfThree(1, 2, 3) == 6)\nassert(sumOfThree(-4, 4, 0) == 0)"),
    ("func reversedWordOrder(_ sentence: String) -> String",
     "Return the words of a space-separated sentence in reverse order, joined by single spaces.", "",
     'assert(reversedWordOrder("red green blue") == "blue green red")\nassert(reversedWordOrder("solo") == "solo")'),
    ("func productUpTo(_ n: Int) -> Int",
     "Return 1 * 2 * ... * n for n >= 1, and 1 when n is 0.", "",
     "assert(productUpTo(0) == 1)\nassert(productUpTo(4) == 24)"),
    ("func parseNonNegative(_ text: String) -> Int?",
     "Parse a string of decimal digits into an Int. Return nil for an empty string or any non-digit character.", "",
     'assert(parseNonNegative("042") == 42)\nassert(parseNonNegative("4a") == nil)\nassert(parseNonNegative("") == nil)'),
    ("func widestNeighbourGap(_ values: [Int]) -> Int",
     "Return the largest absolute difference between adjacent elements, or 0 for fewer than two elements.", "",
     "assert(widestNeighbourGap([3, 10, 4]) == 7)\nassert(widestNeighbourGap([5]) == 0)"),
    ("func tallyVowelLetters(_ text: String) -> Int",
     "Count the letters a, e, i, o and u in a string, ignoring case.", "",
     'assert(tallyVowelLetters("Swift Code") == 3)\nassert(tallyVowelLetters("rhythm") == 0)'),
    ("func isMultipleOfSeven(_ n: Int) -> Bool",
     "Return true when n is divisible by 7.", "",
     "assert(isMultipleOfSeven(21))\nassert(!isMultipleOfSeven(22))\nassert(isMultipleOfSeven(0))"),
    ("func cumulativeTotals(_ values: [Int]) -> [Int]",
     "Return the running totals of an array (element i is the sum of values[0...i]).", "",
     "assert(cumulativeTotals([1, 2, 3]) == [1, 3, 6])\nassert(cumulativeTotals([]) == [])"),
    ("func taxicabSpan(_ a: GridSpot, _ b: GridSpot) -> Int",
     "Return the taxicab distance |a.col - b.col| + |a.row - b.row| between two grid spots.",
     "struct GridSpot {\n    let col: Int\n    let row: Int\n}",
     "assert(taxicabSpan(GridSpot(col: 0, row: 0), GridSpot(col: 2, row: -3)) == 5)"),
    ("func tileCount(of plot: Plot) -> Int",
     "Return how many unit tiles cover a plot: side * side for a square, w * h for a strip.",
     "enum Plot {\n    case square(side: Int)\n    case strip(w: Int, h: Int)\n}",
     "assert(tileCount(of: .square(side: 3)) == 9)\nassert(tileCount(of: .strip(w: 2, h: 5)) == 10)"),
    ("func spend(_ amount: Int, from wallet: inout Wallet) throws",
     "Subtract amount from the wallet's coins, or throw WalletError.short when there are not enough coins.",
     "struct Wallet {\n    var coins: Int\n}\n\nenum WalletError: Error, Equatable {\n    case short\n}",
     "var w = Wallet(coins: 5)\ntry! spend(3, from: &w)\nassert(w.coins == 2)\n"
     "do { try spend(9, from: &w); assert(false) } catch { assert((error as? WalletError) == .short) }"),
    ("func welcomeLine(for member: Labelled) -> String",
     'Return "Welcome, <label>!" for any value with a label.',
     "protocol Labelled {\n    var label: String { get }\n}\n\nstruct Guest: Labelled {\n    let label: String\n}",
     'assert(welcomeLine(for: Guest(label: "Ada")) == "Welcome, Ada!")'),
)


def toy_rows() -> list[dict]:
    """RL-shaped toy items (system, user, context, tests). No `assistant`: SFT targets are self-generated."""
    from eval.benchmarks import SWIFTEVAL_CONTEXT_BLOCK, SWIFTEVAL_USER_TEMPLATE

    rows = []
    for i, (entry, task, ctx, tests) in enumerate(TOY_TASKS):
        block = SWIFTEVAL_CONTEXT_BLOCK.format(context=ctx) if ctx else ""
        rows.append({"id": f"r4_smoke_toy_{i:02d}", "kind": "unit_assert", "system": SYSTEM_PROMPT,
                     "user": SWIFTEVAL_USER_TEMPLATE.format(query=task, context_block=block, entrypoint=entry),
                     "context": ctx, "tests": tests, "entrypoint": entry, "smoke_fixture": True})
    return rows


# ---------------------------------------------------------------- small utilities

def percentiles(xs: list[float]) -> dict:
    """min / median / p90 / max with linear interpolation (empty list -> Nones)."""
    if not xs:
        return {"n": 0, "min": None, "median": None, "p90": None, "max": None, "mean": None}
    s = sorted(float(x) for x in xs)

    def q(p: float) -> float:
        k = (len(s) - 1) * p
        lo, hi = math.floor(k), math.ceil(k)
        return s[lo] + (s[hi] - s[lo]) * (k - lo)

    return {"n": len(s), "min": s[0], "median": q(0.5), "p90": q(0.9), "max": s[-1], "mean": sum(s) / len(s)}


def _round_up_2sig(x: float) -> float:
    if x <= 0:
        return 0.0
    e = math.floor(math.log10(x)) - 1
    return math.ceil(x / 10 ** e) * 10 ** e


def suggest_max_kl(step_kls: list[float], *, flagged: float = FLAGGED_LOOSE_MAX_KL) -> dict:
    """A `--max-kl` for `--kl-guard-mode old_policy`, from the measured per-step KL to the rollout policy.

    Rule: the larger of 2 x p90 and 1.25 x max, rounded up to two significant figures, so the guard only trips on
    steps well outside this run's range. Fewer than 4 measured steps gives no suggestion.
    """
    st = percentiles([x for x in step_kls if math.isfinite(x)])
    out = {"rule": "max(2 * p90, 1.25 * max), rounded up to 2 significant figures", "observed": st,
           "flagged_loose_default": flagged, "suggested_max_kl": None, "note": ""}
    if st["n"] < 4:
        out["note"] = "fewer than 4 measured step_kl values; no suggestion"
        return out
    sug = _round_up_2sig(max(2.0 * st["p90"], 1.25 * st["max"]))
    out["suggested_max_kl"] = sug
    out["ratio_flagged_to_suggested"] = round(flagged / sug, 2) if sug > 0 else None
    out["note"] = ("calibrated on a short smoke run with toy prompts; recheck on the first real Round 4 steps "
                   "before freezing it")
    return out


def sync(device) -> None:
    import torch
    if device.type == "cuda":
        torch.cuda.synchronize()


def reset_peak(device) -> None:
    import torch
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()


def peak_gb(device) -> dict:
    import torch
    if device.type != "cuda":
        return {"peak_allocated_gb": None, "peak_reserved_gb": None}
    return {"peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1024 ** 3, 3),
            "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1024 ** 3, 3)}


def free(device) -> None:
    import torch
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def write_json_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str), encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------- environment

def env_probe(device, *, n_params: int | None, cpu_dry_run: bool) -> dict:
    import torch
    import transformers

    from scripts.bf16_optim import BYTES_PER_PARAM, resolve_precision, static_footprint_gb
    info: dict[str, Any] = {"python": platform.python_version(), "platform": platform.platform(),
                            "torch": torch.__version__, "transformers": transformers.__version__,
                            "cuda_available": torch.cuda.is_available(), "cpu_dry_run": cpu_dry_run}
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        info.update(gpu=props.name, vram_gb=round(props.total_memory / 1024 ** 3, 2), cuda=torch.version.cuda,
                    capability=list(torch.cuda.get_device_capability(0)),
                    bf16_supported=bool(torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()))
    else:
        info.update(gpu=None, vram_gb=None, cuda=None, bf16_supported=True)
    if cpu_dry_run:
        info["swift_version"] = "not probed (dry run never calls a host toolchain)"
    else:
        try:
            p = subprocess.run(["swift", "--version"], capture_output=True, text=True, timeout=60)
            text = (p.stdout or p.stderr).strip()
            info["swift_version"] = text.splitlines()[0] if text else ""
        except (OSError, subprocess.TimeoutExpired) as e:
            info["swift_version"] = f"unavailable ({type(e).__name__})"
    if n_params:
        vram = info["vram_gb"] or 22.5  # dry run: assume an L4 for the verdict
        info["n_params"] = n_params
        info["auto_precision"] = resolve_precision("auto", lora=False, n_params=n_params, vram_gb=vram,
                                                   bf16_ok=info["bf16_supported"])
        info["static_footprint_gb"] = {k: round(static_footprint_gb(k, n_params), 3) for k in BYTES_PER_PARAM}
    return info


# ---------------------------------------------------------------- model loading

def make_dry_run_base(out_dir: Path, tokenizer_dir: Path, *, seed: int = 0) -> Path:
    """A tiny random Qwen2 checkpoint with the real tokenizer, so the dry run uses the same loading path."""
    import torch
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

    base = out_dir / "dry_run_base"
    if (base / "config.json").is_file():
        return base
    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True)
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=4096,
                      tie_word_embeddings=True, bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id)
    model = Qwen2ForCausalLM(cfg).to(torch.bfloat16)
    base.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(base)
    tok.save_pretrained(base)
    return base


def load_trainable(model_id: str, precision: str, device, low_dtype):
    """Load and cast a full fine-tuning model exactly as the SFT/GRPO scripts do."""
    from scripts.bf16_optim import cast_parameters_, load_dtype_for, train_dtype
    from scripts.colab_phase2_sft import load_base_model
    model = load_base_model(model_id, load_dtype_for(precision, lora=False, low_dtype=low_dtype))
    cast_parameters_(model, train_dtype(precision, low_dtype))
    return model.to(device)


# ---------------------------------------------------------------- SFT targets

def self_generated_sft_rows(model, tok, rows: list[dict], device, *, max_new_tokens: int, autocast) -> list[dict]:
    """SFT rows whose targets are the base model's own greedy completions, wrapped in a swift fence."""
    import torch

    from eval.benchmarks import extract_code
    from scripts.colab_phase2_sft import render_chat
    tok.padding_side = "left"
    prompts = [render_chat(tok, [{"role": "system", "content": r["system"]}, {"role": "user", "content": r["user"]}],
                           add_generation_prompt=True, thinking="off") for r in rows]
    enc = tok(prompts, return_tensors="pt", padding=True).to(device)
    model.eval()
    with torch.no_grad(), autocast():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    res = []
    for r, ids in zip(rows, out[:, enc["input_ids"].shape[1]:]):
        text = tok.decode(ids, skip_special_tokens=True)
        code = extract_code(text).strip() or "// empty completion"
        res.append({**r, "assistant": f"```swift\n{code}\n```", "target_source": "base_model_greedy"})
    return res


# ---------------------------------------------------------------- SFT profile

def step_batches(data: list, micro_batch: int, grad_accum: int, step: int, seed: int) -> list[list]:
    """The micro-batches of optimizer step `step` (0-based): a deterministic cycle over a seeded order."""
    rng = random.Random(seed)
    order = list(range(len(data)))
    rng.shuffle(order)
    eff = micro_batch * grad_accum
    idx = [order[(step * eff + i) % len(order)] for i in range(eff)]
    return [[data[j] for j in idx[i:i + micro_batch]] for i in range(0, eff, micro_batch)]


def sft_train_step(model, optimizer, scheduler, params, batches, pad_id, device, amp) -> dict:
    """One optimizer step as in colab_phase2_sft (token-weighted accumulation, clip 1.0)."""
    import torch

    from scripts.colab_phase2_sft import make_batch
    from scripts.train_state import micro_batch_weights, shifted_label_count
    weights = micro_batch_weights([sum(shifted_label_count(l) for _, l in sub) for sub in batches], "token")
    loss_sum, tokens = 0.0, 0
    for sub, w in zip(batches, weights):
        ids, mask, labs = make_batch(sub, pad_id, device)
        tokens += int(mask.sum())
        with amp():
            out = model(input_ids=ids, attention_mask=mask, labels=labs)
        loss = out.loss.float() * w
        loss.backward()
        loss_sum += float(loss.item())
    gnorm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    return {"loss": loss_sum, "grad_norm": gnorm, "tokens": tokens}


def master_snapshot(model, optimizer) -> dict:
    """fp32 CPU copies of the master weights. On CPU, `fp32_master_state` may alias live fp32 parameters
    (`.float().to("cpu")` is a no-op there), so the copies are made explicit."""
    from scripts.bf16_optim import fp32_master_state
    out = fp32_master_state(model, optimizer)
    if next(model.parameters()).device.type == "cpu":
        out = {k: v.clone() for k, v in out.items()}
    return out


def update_stats(before: dict, after: dict) -> dict:
    """Share of fp32 master elements that moved (overall, RMSNorm weights, visible after a bf16 cast) and norms."""
    import torch
    tot = moved = norm_tot = norm_moved = bf_moved = 0
    d2 = w2 = 0.0
    for k, b in before.items():
        a = after[k]
        diff = a != b
        tot += b.numel()
        moved += int(diff.sum())
        bf_moved += int((a.to(torch.bfloat16) != b.to(torch.bfloat16)).sum())
        if "norm" in k:
            norm_tot += b.numel()
            norm_moved += int(diff.sum())
        d = (a.double() - b.double())
        d2 += float(d.square().sum())
        w2 += float(b.double().square().sum())
    return {"elements": tot, "frac_moved": round(moved / max(1, tot), 6),
            "frac_moved_bf16_visible": round(bf_moved / max(1, tot), 6),
            "rmsnorm_elements": norm_tot, "rmsnorm_frac_moved": round(norm_moved / max(1, norm_tot), 6),
            "update_norm": math.sqrt(d2), "relative_update_norm": math.sqrt(d2) / max(1e-30, math.sqrt(w2))}


def sft_lr_lambda(total_steps: int) -> Callable[[int], float]:
    """The SFT schedule of colab_phase2_sft: 6% linear warmup, cosine to a 0.05 floor."""
    warm = max(1, int(0.06 * total_steps))
    return lambda s: (s + 1) / warm if s < warm else \
        max(0.05, 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total_steps - warm))))


def grpo_lr_lambda(total_steps: int, warmup: int = 3) -> Callable[[int], float]:
    """The GRPO schedule of colab_phase3_grpo: linear warmup, cosine to 10%."""
    warm = max(0, min(warmup, total_steps))
    return lambda s: (s + 1) / warm if warm and s < warm else \
        0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total_steps - warm))))


def build_trainer(model_id: str, precision: str, device, low_dtype, *, lr: float,
                  lr_lambda: Callable[[int], float]):
    import torch

    from scripts.bf16_optim import autocast_factory, make_optimizer
    from scripts.lora_utils import enable_grad_checkpointing, trainable_parameters
    model = load_trainable(model_id, precision, device, low_dtype)
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    enable_grad_checkpointing(model)
    model.train()
    params = trainable_parameters(model)
    opt = make_optimizer(precision, params, lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    return model, params, opt, sched, autocast_factory(precision, device)


def optimizer_kind(opt) -> dict:
    from scripts.bf16_optim import KahanAdamW
    if isinstance(opt, KahanAdamW):
        return {"optimizer": "KahanAdamW", "fused": False}
    return {"optimizer": type(opt).__name__, "fused": bool(opt.defaults.get("fused"))}


def sft_profile(args, precision: str, model_id: str, tok, data: list, device, low_dtype, out_dir: Path,
                *, save_ckpt: bool) -> dict:
    """N SFT steps in one precision, plus the resume check (unless skipped) and an optional bf16 + fp32 save."""
    import torch

    from scripts.bf16_optim import (FP32_WEIGHTS_FILE, KahanAdamW, save_bf16_pretrained, save_fp32_weights)
    from scripts.train_state import (atomic_write_dir, fingerprint, load_train_state, restore_trainable,
                                     save_train_state, set_torch_rng_state, torch_loader, torch_rng_state,
                                     torch_saver, trainable_state)
    free(device)
    reset_peak(device)
    n = args.sft_steps
    torch.manual_seed(args.seed)
    model, params, opt, sched, amp = build_trainer(model_id, precision, device, low_dtype, lr=args.lr,
                                                   lr_lambda=sft_lr_lambda(n))
    rep: dict[str, Any] = {"precision": precision, "steps": n, **optimizer_kind(opt),
                           "param_dtype": str(next(model.parameters()).dtype)}
    before = master_snapshot(model, opt)
    k = max(1, n // 2) if n >= 2 else None  # resume point: state saved after step k, step k+1 replayed
    fp = fingerprint({"kind": "r4_smoke_sft", "precision": precision, "model": model_id, "seed": args.seed,
                      "lr": args.lr, "steps": n})
    state_dir = out_dir / f"state_sft_{precision}"
    steps, cont_after = [], None
    for s in range(n):
        batches = step_batches(data, args.micro_batch, args.grad_accum, s, args.seed)
        sync(device)
        t0 = time.perf_counter()
        r = sft_train_step(model, opt, sched, params, batches, tok.pad_token_id, device, amp)
        sync(device)
        dt = time.perf_counter() - t0
        steps.append({"step": s + 1, "sec": round(dt, 4), "loss": r["loss"], "grad_norm": r["grad_norm"],
                      "tokens": r["tokens"], "tokens_per_sec": round(r["tokens"] / dt, 1) if dt > 0 else None})
        if k is not None and not args.skip_resume_check and s + 1 == k:
            save_train_state(state_dir, tensors={"trainable": trainable_state(model), "optimizer": opt.state_dict(),
                                                 "scheduler": sched.state_dict(), "torch_rng": torch_rng_state()},
                             meta={"kind": "r4_smoke_sft", "fingerprint": fp, "step": k}, saver=torch_saver)
        if k is not None and not args.skip_resume_check and s + 1 == k + 1:
            cont_after = master_snapshot(model, opt)
    after = master_snapshot(model, opt)
    timed = steps[1:] if len(steps) > 1 else steps  # step 1 carries warm-up (allocator, kernels, autotune)
    rep["timing"] = {"sec_per_step": percentiles([x["sec"] for x in timed]),
                     "tokens_per_sec_median": percentiles([x["tokens_per_sec"] or 0.0 for x in timed])["median"],
                     "first_step_sec": steps[0]["sec"] if steps else None, **peak_gb(device)}
    rep["finite"] = all(math.isfinite(x["loss"]) and math.isfinite(x["grad_norm"]) for x in steps)
    rep["loss_first_last"] = [steps[0]["loss"], steps[-1]["loss"]] if steps else []
    rep["update"] = update_stats(before, after)
    rep["steps_log"] = steps
    if save_ckpt:
        ck = out_dir / f"sft_{precision}"
        master = master_snapshot(model, opt)

        def build(tmp: Path) -> None:
            save_bf16_pretrained(model, tmp, torch.bfloat16)
            tok.save_pretrained(tmp)
            save_fp32_weights(master, tmp / FP32_WEIGHTS_FILE, precision=precision)

        atomic_write_dir(ck, build)
        rep["checkpoint"] = str(ck)
        del master
    del model, params, opt, sched, before, after
    free(device)

    if k is None or args.skip_resume_check:
        rep["resume"] = {"skipped": True}
        return rep
    # Resume: a fresh model and optimizer, restored from the saved state, replay step k+1.
    model, params, opt, sched, amp = build_trainer(model_id, precision, device, low_dtype, lr=args.lr,
                                                   lr_lambda=sft_lr_lambda(n))
    loaded = load_train_state(state_dir, expected_fingerprint=fp, loader=torch_loader)
    tensors, meta = loaded
    restore_trainable(model, tensors["trainable"])
    opt.load_state_dict(tensors["optimizer"])
    sched.load_state_dict(tensors["scheduler"])
    set_torch_rng_state(tensors["torch_rng"])
    checks: dict[str, Any] = {"skipped": False, "saved_after_step": int(meta["step"])}
    step_dtypes = {str(st["step"].dtype) for st in opt.state.values() if "step" in st and torch.is_tensor(st["step"])}
    checks["step_dtypes"] = sorted(step_dtypes)
    if isinstance(opt, KahanAdamW):
        checks["master_lo_dtypes"] = sorted({str(st["master_lo"].dtype) for st in opt.state.values()
                                             if "master_lo" in st})
    r = sft_train_step(model, opt, sched, params, step_batches(data, args.micro_batch, args.grad_accum, k, args.seed),
                       tok.pad_token_id, device, amp)
    resumed = master_snapshot(model, opt)
    max_diff, n_diff, n_tot, w_max = 0.0, 0, 0, 0.0
    for name, a in cont_after.items():
        b = resumed[name]
        d = (a.double() - b.double()).abs()
        max_diff = max(max_diff, float(d.max()))
        n_diff += int((a != b).sum())
        n_tot += a.numel()
        w_max = max(w_max, float(a.abs().max()))
    checks.update(bit_exact=n_diff == 0, max_abs_diff=max_diff, frac_elements_differ=n_diff / max(1, n_tot),
                  replay_loss=r["loss"])
    tol = args.resume_tol
    kahan_ok = (not isinstance(opt, KahanAdamW)) or checks.get("master_lo_dtypes") == ["torch.int16"]
    checks["passed"] = bool((checks["bit_exact"] or max_diff <= tol) and checks["step_dtypes"] in (
        ["torch.float32"], []) and kahan_ok)
    checks["tolerance_abs"] = tol
    rep["resume"] = checks
    del model, params, opt, sched, resumed, cont_after, tensors
    shutil.rmtree(state_dir, ignore_errors=True)
    free(device)
    return rep


# ---------------------------------------------------------------- GRPO profile

class TimedPool:
    """Wraps a compile pool and records each compile's wall time."""

    def __init__(self, pool) -> None:
        self.pool = pool
        self.times: list[float] = []

    def compile(self, source: str, flags=("-swift-version", "5", "-Onone")):
        t0 = time.perf_counter()
        try:
            return self.pool.compile(source, flags=flags)
        finally:
            self.times.append(time.perf_counter() - t0)


def mock_score(item: dict, completion: str, *, compile_reward: float = 0.15) -> tuple[float, str]:
    """Deterministic stand-in for the Swift reward (dry run only): a hash of the completion picks the status."""
    import hashlib
    h = int(hashlib.sha256((item["id"] + "\0" + completion).encode()).hexdigest()[:8], 16) % 4
    return [(1.0, "pass"), (compile_reward, "compiled_only"), (0.0, "compile_error"), (-0.15, "empty")][h]


def grpo_profile(args, sft_ckpt: Path, tok, rows: list[dict], device, low_dtype, out_dir: Path,
                 scorer: Callable[[dict, str], tuple[float, str]], timed_pool: TimedPool | None) -> dict:
    """GRPO steps with the trainer's own rollout scoring, advantages, dynamic sampling and PPO update."""
    import torch

    from scripts.bf16_optim import FP32_WEIGHTS_FILE, save_bf16_pretrained, save_fp32_weights
    from scripts.colab_phase2_sft import load_base_model, render_chat
    from scripts.colab_phase3_grpo import (group_advantages, logprob_temperature, ppo_update,
                                           refill_zero_variance_groups, sequence_token_logprobs)
    from scripts.lora_utils import enable_grad_checkpointing
    from scripts.train_state import atomic_write_dir
    free(device)
    reset_peak(device)
    precision = GRPO_PRECISION
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    model, params, opt, sched, amp = build_trainer(str(sft_ckpt), precision, device, low_dtype, lr=args.grpo_lr,
                                                   lr_lambda=grpo_lr_lambda(args.grpo_steps))
    ref = load_base_model(str(sft_ckpt), low_dtype)  # frozen reference stays bf16, as in the trainer
    offload_ref = device.type == "cuda" and (torch.cuda.get_device_properties(0).total_memory / 1024 ** 3) < 35
    if not offload_ref:
        ref = ref.to(device)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    lp_temp = logprob_temperature("unit", args.temp)
    logprob_fn = lambda m, seq, pl: sequence_token_logprobs(m, seq, pl, temperature=lp_temp)  # noqa: E731
    ctx_pool = [r for r in rows if r["context"].strip()]
    algo_pool = [r for r in rows if not r["context"].strip()]
    queues: dict[str, list] = {"ctx": [], "algo": []}

    def draw(pool: str) -> dict:
        q = queues[pool]
        if not q:
            q.extend(ctx_pool if pool == "ctx" else algo_pool)
            rng.shuffle(q)
        return q.pop()

    G = args.grpo_g
    gen_time = [0.0]
    score_time = [0.0]

    def rollout(slots: list[tuple[dict, str]]) -> list[dict]:
        model.eval()
        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        model.config.use_cache = True
        tok.padding_side = "left"
        probs = [p for p, _ in slots]
        prompts = [render_chat(tok, [{"role": "system", "content": p["system"]},
                                     {"role": "user", "content": p["user"]}], add_generation_prompt=True,
                               thinking="off") for p in probs for _ in range(G)]
        enc = tok(prompts, return_tensors="pt", padding=True).to(device)
        in_len = enc["input_ids"].shape[1]
        sync(device)
        t0 = time.perf_counter()
        with torch.no_grad(), amp():
            out = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=True, temperature=args.temp,
                                 top_p=0.95, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        sync(device)
        gen_time[0] += time.perf_counter() - t0
        p_ids, c_ids, texts = [], [], []
        for i in range(len(prompts)):
            p_ids.append([int(x) for x, m in zip(enc["input_ids"][i].tolist(), enc["attention_mask"][i].tolist())
                          if m == 1])
            c = []
            for t in out[i][in_len:].tolist():
                c.append(int(t))
                if t == tok.eos_token_id:
                    break
            c_ids.append(c or [tok.eos_token_id])
            texts.append(tok.decode(c_ids[-1], skip_special_tokens=True))
        t0 = time.perf_counter()
        from concurrent.futures import ThreadPoolExecutor
        expanded = [p for p in probs for _ in range(G)]
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            scored = list(ex.map(lambda pr: scorer(pr[0], pr[1]), zip(expanded, texts)))
        score_time[0] += time.perf_counter() - t0
        return [{"prob": prob, "pool": pool, "prompt_ids": p_ids[j * G:(j + 1) * G],
                 "comp_ids": c_ids[j * G:(j + 1) * G], "rewards": [s[0] for s in scored[j * G:(j + 1) * G]],
                 "statuses": [s[1] for s in scored[j * G:(j + 1) * G]]} for j, (prob, pool) in enumerate(slots)]

    logs = []
    for step in range(1, args.grpo_steps + 1):
        reset_peak(device)
        gen_time[0] = score_time[0] = 0.0
        n_compiles_before = len(timed_pool.times) if timed_pool else 0
        n_ctx = max(1, min(args.grpo_prompts_per_step - 1, round(args.grpo_prompts_per_step * 0.4))) \
            if args.grpo_prompts_per_step > 1 else 0
        slots = [(draw("ctx"), "ctx") for _ in range(n_ctx)] + \
                [(draw("algo"), "algo") for _ in range(args.grpo_prompts_per_step - n_ctx)]
        rng.shuffle(slots)
        groups = rollout(slots)
        rewards0 = [r for g in groups for r in g["rewards"]]
        refill = refill_zero_variance_groups(groups, max_retries=args.max_zero_var_retries, draw=draw,
                                             rollout=rollout)
        rewards = [r for g in groups for r in g["rewards"]]
        pids = [x for g in groups for x in g["prompt_ids"]]
        cids = [x for g in groups for x in g["comp_ids"]]
        advs, active = group_advantages(rewards, G, "std")
        act = [i for i, a in enumerate(advs) if abs(a) > 1e-6 and len(cids[i]) > 1]
        mu = sum(rewards) / len(rewards)
        entry = {"step": step, "reward_mean_scheduled": round(sum(rewards0) / len(rewards0), 4),
                 "reward_mean": round(mu, 4),
                 "reward_std": round(math.sqrt(sum((x - mu) ** 2 for x in rewards) / len(rewards)), 4),
                 "statuses": {s: sum(1 for g in groups for x in g["statuses"] if x == s)
                              for s in sorted({x for g in groups for x in g["statuses"]})},
                 "active_groups": active, "active_rollouts": len(act), **refill,
                 "gen_sec": round(gen_time[0], 3), "score_sec": round(score_time[0], 3)}
        if timed_pool:
            ct = timed_pool.times[n_compiles_before:]
            entry["compile_sec"] = {"n": len(ct), "mean": round(sum(ct) / len(ct), 3) if ct else None,
                                    "max": round(max(ct), 3) if ct else None}
        if not act:
            sched.step()
            entry.update(skipped=True, ppo_epochs_run=0, step_kl=None, ref_kl=None, **peak_gb(device))
            logs.append(entry)
            continue
        sync(device)
        t0 = time.perf_counter()
        seqs, plens, old, refl = [], [], [], []
        with torch.no_grad():
            for i in act:
                seq = torch.tensor([pids[i] + cids[i]], dtype=torch.long, device=device)
                seqs.append(seq)
                plens.append(len(pids[i]))
                with amp():
                    old.append(logprob_fn(model, seq, len(pids[i])).detach())
            if offload_ref:
                ref.to(device)
            for seq, pl in zip(seqs, plens):
                with amp():
                    refl.append(logprob_fn(ref, seq, pl).detach())
            if offload_ref:
                ref.to("cpu")
                free(device)
        sync(device)
        entry["logprob_sec"] = round(time.perf_counter() - t0, 3)
        model.train()
        model.config.use_cache = False
        enable_grad_checkpointing(model)
        t0 = time.perf_counter()
        upd = ppo_update(model, opt, params, seqs=seqs, p_lens=plens, old_lps=old, ref_lps=refl,
                         advs=[advs[i] for i in act], ppo_epochs=2, clip_eps=0.2, clip_eps_high=0.28,
                         kl_beta=0.015, max_kl=args.grpo_max_kl, kl_guard_mode="old_policy", loss_agg="token",
                         logprob_fn=logprob_fn, autocast=amp, log=lambda m: None)
        sync(device)
        sched.step()
        entry.update(update_sec=round(time.perf_counter() - t0, 3), ppo_epochs_run=upd["ppo_epochs_run"],
                     step_kl=upd["step_kl"], ref_kl=upd["kl"], loss=upd["loss"], kl_guard=upd["kl_guard"],
                     finite=all(math.isfinite(x) for x in (upd["step_kl"], upd["kl"], upd["loss"])),
                     **peak_gb(device))
        logs.append(entry)
    measured = [x["step_kl"] for x in logs if x.get("ppo_epochs_run", 0) >= 2 and x.get("step_kl") is not None]
    rep: dict[str, Any] = {
        "precision": precision, "steps": args.grpo_steps, "group_size": G,
        "prompts_per_step": args.grpo_prompts_per_step, **optimizer_kind(opt),
        "controls": {"loss_agg": "token", "clip_eps": 0.2, "clip_eps_high": 0.28, "kl_guard_mode": "old_policy",
                     "max_kl": args.grpo_max_kl, "kl_beta": 0.015, "ppo_epochs": 2, "advantage_norm": "std",
                     "max_zero_var_retries": args.max_zero_var_retries, "logprob_temp": "unit",
                     "max_new_tokens": args.max_new_tokens, "temp": args.temp, "lr": args.grpo_lr},
        "offload_ref": offload_ref, "steps_log": logs,
        "step_kl": percentiles(measured), "ref_kl": percentiles([x["ref_kl"] for x in logs if x.get("ref_kl") is not None]),
        "max_kl_calibration": suggest_max_kl(measured),
        "kl_guard_trips": sum(1 for x in logs if x.get("kl_guard")),
        "skipped_steps": sum(1 for x in logs if x.get("skipped")),
        "finite": all(x.get("finite", True) for x in logs),
        "latency_sec": {k: percentiles([x[k] for x in logs if x.get(k) is not None])
                        for k in ("gen_sec", "score_sec", "logprob_sec", "update_sec")},
        "peak_allocated_gb_max": max((x.get("peak_allocated_gb") or 0.0 for x in logs), default=None),
    }
    # Save the bf16 checkpoint plus fp32 master weights, then check the reload.
    ck = out_dir / f"grpo_{precision}"
    master = master_snapshot(model, opt)

    def build(tmp: Path) -> None:
        save_bf16_pretrained(model, tmp, torch.bfloat16)
        tok.save_pretrained(tmp)
        save_fp32_weights(master, tmp / FP32_WEIGHTS_FILE, precision=precision)

    atomic_write_dir(ck, build)
    live_bf16 = {n: p.detach().to("cpu", torch.bfloat16) for n, p in model.named_parameters()}
    del model, params, opt, sched, ref, master
    free(device)
    reloaded = load_base_model(str(ck), torch.bfloat16)
    named = dict(reloaded.named_parameters())
    mism = sum(int((named[n].detach().cpu() != v).sum()) for n, v in live_bf16.items() if n in named)
    missing = sorted(set(live_bf16) - set(named))
    reloaded = reloaded.to(device).eval()
    with torch.no_grad():
        ids = torch.tensor([[tok.eos_token_id or 0] * 8], device=device)
        logits = reloaded(input_ids=ids).logits.float()
    rep["checkpoint"] = str(ck)
    rep["reload"] = {"bf16_elements_differ": mism, "missing_params": missing, "logits_finite":
                     bool(torch.isfinite(logits).all()),
                     "passed": mism == 0 and not missing and bool(torch.isfinite(logits).all())}
    del reloaded, live_bf16
    free(device)
    return rep


# ---------------------------------------------------------------- soup

def soup_check(sft_ckpt: Path, grpo_ckpt: Path, alphas=SOUP_ALPHAS) -> dict:
    """`--fp32-parents auto` against bf16 parents on the smoke checkpoints (CPU; no benchmark is scored)."""
    import torch

    from scripts.colab_phase2_sft import load_base_model
    from scripts.colab_soup_sweep import interpolate_into, load_parent_sources
    m_sft = load_base_model(str(sft_ckpt), torch.bfloat16)
    sd_sft = {k: v.detach().cpu() for k, v in m_sft.state_dict().items()}
    del m_sft
    shell = load_base_model(str(grpo_ckpt), torch.bfloat16)
    sd_grpo = {k: v.detach().cpu() for k, v in shell.state_dict().items()}
    out: dict[str, Any] = {"alphas": list(alphas)}
    for mode in ("auto", "never"):
        s_src, s_kind = load_parent_sources(sft_ckpt, sd_sft, mode)
        g_src, g_kind = load_parent_sources(grpo_ckpt, sd_grpo, mode)
        out[f"fp32_parents_{mode}"] = {
            "parent_precision": {"sft": s_kind, "grpo": g_kind},
            "soup_bf16_cast": {f"{a:.2f}": interpolate_into(shell, s_src, g_src, a, torch.bfloat16, stats=True)
                               for a in alphas}}
    auto = out["fp32_parents_auto"]
    out["passed"] = (auto["parent_precision"] == {"sft": "fp32", "grpo": "fp32"} and
                     all(v["delta_cosine"] is None or math.isfinite(v["delta_cosine"])
                         for v in auto["soup_bf16_cast"].values()))
    del shell, sd_sft, sd_grpo
    gc.collect()
    return out


# ---------------------------------------------------------------- orchestration

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--output-dir", type=Path, default=Path("/content/r4_smoke_profile"))
    ap.add_argument("--backup-dir", type=Path, default=None, help="Optional Drive directory for the report.")
    ap.add_argument("--sft-steps", type=int, default=12)
    ap.add_argument("--grpo-steps", type=int, default=8)
    ap.add_argument("--grpo-g", type=int, default=4)
    ap.add_argument("--grpo-prompts-per-step", type=int, default=2)
    ap.add_argument("--precisions", default="fp32_master_bf16,bf16_kahan")
    ap.add_argument("--skip-resume-check", action="store_true")
    ap.add_argument("--cpu-dry-run", action="store_true",
                    help="Offline CPU check: tiny random Qwen2 model with the local tokenizer, mocked Swift reward.")
    ap.add_argument("--dry-run-tokenizer", type=Path, default=DRY_RUN_TOKENIZER)
    ap.add_argument("--grpo-max-kl", type=float, default=10.0,
                    help="old_policy KL guard; the large default keeps it non-blocking so step_kl is telemetry.")
    ap.add_argument("--max-zero-var-retries", type=int, default=2, help="DAPO dynamic sampling rounds per step.")
    ap.add_argument("--lr", type=float, default=2e-5, help="SFT learning rate.")
    ap.add_argument("--grpo-lr", type=float, default=1e-5)
    ap.add_argument("--micro-batch", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--sft-target-tokens", type=int, default=256, help="Greedy tokens for self-generated targets.")
    ap.add_argument("--max-new-tokens", type=int, default=384, help="GRPO rollout length.")
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--resume-tol", type=float, default=1e-6, help="Absolute tolerance when replay is not bit-exact.")
    ap.add_argument("--workers", type=int, default=min(8, max(2, os.cpu_count() or 4)))
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    a.precision_list = [p.strip() for p in a.precisions.split(",") if p.strip()]
    from scripts.bf16_optim import PRECISIONS
    bad = [p for p in a.precision_list if p not in PRECISIONS]
    if bad or not a.precision_list:
        ap.error(f"--precisions must name some of {PRECISIONS}, got {a.precisions!r}")
    if a.cpu_dry_run:  # keep the offline check quick
        a.sft_target_tokens = min(a.sft_target_tokens, 24)
        a.max_new_tokens = min(a.max_new_tokens, 16)
    return a


def summary_table(rep: dict) -> str:
    lines = ["", "=== R4 smoke profile (engineering only) ===",
             f"device={rep['env'].get('gpu') or 'cpu'} vram={rep['env'].get('vram_gb')} "
             f"auto_precision={rep['env'].get('auto_precision')} swift={rep['env'].get('swift_version')}",
             f"{'precision':<18}{'opt':<12}{'fused':<7}{'s/step':>8}{'tok/s':>10}{'peakGB':>8}{'moved':>9}"
             f"{'norm_mv':>9}{'resume':>8}"]
    for p, s in rep["sft"].items():
        t = s["timing"]
        lines.append(f"{p:<18}{s['optimizer']:<12}{str(s['fused']):<7}"
                     f"{(t['sec_per_step']['median'] or 0):>8.3f}{(t['tokens_per_sec_median'] or 0):>10.0f}"
                     f"{(t['peak_allocated_gb'] or 0):>8.2f}{s['update']['frac_moved']:>9.4f}"
                     f"{s['update']['rmsnorm_frac_moved']:>9.4f}"
                     f"{('skip' if s['resume'].get('skipped') else ('ok' if s['resume']['passed'] else 'FAIL')):>8}")
    g = rep.get("grpo")
    if g:
        st = g["step_kl"]
        lines.append(f"GRPO {g['precision']}: steps={g['steps']} skipped={g['skipped_steps']} "
                     f"step_kl min/med/p90/max={st['min']}/{st['median']}/{st['p90']}/{st['max']} "
                     f"suggested --max-kl={g['max_kl_calibration']['suggested_max_kl']} "
                     f"reload={'ok' if g['reload']['passed'] else 'FAIL'}")
    s = rep.get("soup")
    if s:
        a = s["fp32_parents_auto"]
        lines.append(f"Soup fp32 parents={a['parent_precision']} " + " ".join(
            f"a{k}:lost={v['frac_delta_lost']}" for k, v in a["soup_bf16_cast"].items()))
    lines.append(f"ALL_CHECKS_PASSED={rep['all_checks_passed']}")
    return "\n".join(lines)


def run(args: argparse.Namespace) -> dict:
    import torch
    from transformers import AutoTokenizer

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    if args.cpu_dry_run:
        device = torch.device("cpu")
        model_id = str(make_dry_run_base(out, args.dry_run_tokenizer, seed=args.seed))
    else:
        if not torch.cuda.is_available():
            raise SystemExit("CUDA GPU required (use --cpu-dry-run for the offline check)")
        device = torch.device("cuda")
        model_id = args.model
    low_dtype = torch.bfloat16
    if device.type == "cuda" and not (torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()):
        raise SystemExit("this profile compares bf16 precisions; it needs a bf16 GPU (L4 or A100)")
    if not args.cpu_dry_run:
        from scripts.colab_scale_run_all import ensure_swift_installed
        ensure_swift_installed(os.environ)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    from scripts.bf16_optim import autocast_factory
    from scripts.colab_phase2_sft import load_base_model, tokenize_sft_examples
    gen_model = load_base_model(model_id, low_dtype).to(device)
    n_params = sum(p.numel() for p in gen_model.parameters())
    rep: dict[str, Any] = {"version": REPORT_VERSION, "engineering_only": True, "efficacy_claims": False,
                           "heldout_eval_files_read": False, "model": model_id, "args": {
                               k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
                           "env": env_probe(device, n_params=n_params, cpu_dry_run=args.cpu_dry_run)}
    print(json.dumps(rep["env"], indent=1, default=str), flush=True)
    rows = toy_rows()
    t0 = time.perf_counter()
    sft_rows = self_generated_sft_rows(gen_model, tok, rows, device, max_new_tokens=args.sft_target_tokens,
                                       autocast=autocast_factory("fp32_master_bf16", device))
    rep["data"] = {"toy_items": len(rows), "context_items": sum(bool(r["context"]) for r in rows),
                   "sft_targets": "base_model_greedy", "target_gen_sec": round(time.perf_counter() - t0, 3)}
    del gen_model
    free(device)
    data = tokenize_sft_examples(sft_rows, tok, thinking="off", max_seq_len=args.max_seq_len)
    if not data:
        raise SystemExit("no SFT examples after tokenization")
    rep["data"]["sft_examples"] = len(data)

    rep["sft"] = {}
    order = sorted(args.precision_list, key=lambda p: p != GRPO_PRECISION)  # GRPO's parent is saved first
    for p in order:
        print(f"--- SFT profile: {p} ({args.sft_steps} steps) ---", flush=True)
        rep["sft"][p] = sft_profile(args, p, model_id, tok, data, device, low_dtype, out,
                                    save_ckpt=(p == GRPO_PRECISION))
        write_json_atomic(out / REPORT_FILE, rep)

    sft_ckpt = out / f"sft_{GRPO_PRECISION}"
    if GRPO_PRECISION in rep["sft"] and args.grpo_steps > 0:
        print(f"--- GRPO profile: {GRPO_PRECISION} ({args.grpo_steps} steps) ---", flush=True)
        if args.cpu_dry_run:
            rep["grpo"] = grpo_profile(args, sft_ckpt, tok, rows, device, low_dtype, out,
                                       lambda item, text: mock_score(item, text), None)
            rep["grpo"]["reward_backend"] = "mock (dry run)"
        else:
            from eval.sandbox import LocalCompilePool
            from scripts.colab_phase3_grpo import score_rollout
            with LocalCompilePool(workers=args.workers) as pool:
                timed = TimedPool(pool)
                rep["grpo"] = grpo_profile(args, sft_ckpt, tok, rows, device, low_dtype, out,
                                           lambda item, text: score_rollout(timed, item, text), timed)
            rep["grpo"]["reward_backend"] = "swift (LocalCompilePool, per-rollout secret marker)"
        write_json_atomic(out / REPORT_FILE, rep)
        print("--- soup check (fp32 parents vs bf16 parents) ---", flush=True)
        rep["soup"] = soup_check(sft_ckpt, Path(rep["grpo"]["checkpoint"]))
    else:
        rep["grpo"] = None
        rep["soup"] = None
    checks = {f"sft_{p}_finite": s["finite"] for p, s in rep["sft"].items()}
    checks.update({f"sft_{p}_moved": s["update"]["frac_moved"] > 0 for p, s in rep["sft"].items()})
    checks.update({f"sft_{p}_resume": s["resume"].get("skipped") or s["resume"]["passed"]
                   for p, s in rep["sft"].items()})
    if rep["grpo"]:
        checks.update(grpo_finite=rep["grpo"]["finite"], grpo_reload=rep["grpo"]["reload"]["passed"],
                      soup=rep["soup"]["passed"])
    rep["checks"] = checks
    rep["all_checks_passed"] = all(checks.values())
    rep["elapsed_sec"] = round(time.time() - t_start, 1)
    write_json_atomic(out / REPORT_FILE, rep)
    print(summary_table(rep), flush=True)
    if args.backup_dir:
        from scripts.train_state import safe_mirror
        rdir = out / "report"
        rdir.mkdir(exist_ok=True)
        shutil.copy2(out / REPORT_FILE, rdir / REPORT_FILE)
        ok, msg = safe_mirror(rdir, args.backup_dir / "r4_smoke_profile_report")
        print(("" if ok else "[WARN] ") + msg, flush=True)
    print("R4_SMOKE_PROFILE_DONE", flush=True)
    return rep


def main(argv: list[str] | None = None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
