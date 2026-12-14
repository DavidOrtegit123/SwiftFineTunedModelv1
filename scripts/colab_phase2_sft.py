"""Phase 2: Full Supervised Fine-Tuning (SFT) + Swift 6.4 Benchmark Evaluation.

Designed for sub-1B Qwen models (Qwen2.5-Coder-0.5B-Instruct, Qwen3-0.6B, Qwen3.5-0.8B)
on Google Colab L4/A100 GPUs. Pure PyTorch + transformers (no trl/datasets version conflicts):
  - Exact assistant-only cross-entropy loss masking (fails closed if the prompt tokens are not a prefix)
  - `--precision`: fp32 master weights under bf16 autocast, Kahan-compensated bf16 AdamW, or the v3 full-bf16
    AdamW (`bf16_pure`); `auto` picks fp32 master weights when they fit (scripts/bf16_optim.py)
  - Gradient checkpointing + AdamW + cosine LR schedule
  - Best validation checkpointing; checkpoints are always saved in bf16
  - Automatic post-SFT evaluation on SwiftEval-25 + HumanEval-Swift using Swift 6.4

v3 reproduction: `--precision bf16_pure --loss-weighting micro_batch`.
"""

from __future__ import annotations

import argparse
import base64
import gc
import io
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from scripts.bf16_optim import (
    FP32_WEIGHTS_FILE,
    PRECISION_CHOICES,
    autocast_factory,
    cast_parameters_,
    fp32_master_state,
    load_dtype_for,
    make_optimizer,
    resolve_precision,
    save_bf16_pretrained,
    save_fp32_weights,
    static_footprint_gb,
    train_dtype,
    want_fp32_weights,
)
from scripts.lora_utils import (
    apply_lora,
    enable_grad_checkpointing,
    save_merged_pretrained,
    trainable_parameters,
)

# Arguments that change the training trajectory; with the data hashes and the resolved precision they form the
# resume fingerprint, so a saved state from a different configuration is refused.
RUN_FP_ARGS = ("thinking", "epochs", "lr", "micro_batch", "grad_accum", "max_seq_len", "lora", "lora_r",
               "lora_alpha", "lora_dropout", "seed", "loss_weighting")
from scripts.train_state import (
    atomic_write_dir,
    epoch_order,
    file_sha256,
    fingerprint,
    load_train_state,
    lora_adapter_state,
    micro_batch_weights,
    resolve_checkpoint_dir,
    restore_from_backup,
    restore_trainable,
    safe_mirror,
    save_train_state,
    set_torch_rng_state,
    shifted_label_count,
    torch_loader,
    torch_rng_state,
    torch_saver,
    trainable_state,
)


def load_base_model(model_id: str, dtype):
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    base_kwargs = {"attn_implementation": "sdpa", "trust_remote_code": True}
    last_err = None
    for cls in (AutoModelForCausalLM, AutoModelForImageTextToText):
        for dtype_key in ("dtype", "torch_dtype"):
            try:
                return cls.from_pretrained(model_id, **{dtype_key: dtype}, **base_kwargs)
            except TypeError as e:
                last_err = e
                continue
            except (ValueError, KeyError) as e:
                last_err = e
                break
    raise RuntimeError(f"Could not load {model_id}: {last_err}")


def render_chat(tokenizer, messages: list[dict], *, add_generation_prompt: bool, thinking: str) -> str:
    kwargs = {"tokenize": False, "add_generation_prompt": add_generation_prompt}
    try:
        return tokenizer.apply_chat_template(messages, enable_thinking=(thinking == "on"), **kwargs)
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


def tokenize_sft_examples(
    rows: list[dict],
    tokenizer,
    *,
    thinking: str = "off",
    max_seq_len: int = 2048,
) -> list[tuple[list[int], list[int]]]:
    """Build (input_ids, labels) pairs with prompt tokens masked to -100.

    The prompt's tokens must be a prefix of the full conversation's tokens, or the mask would cover the wrong
    tokens. A mismatch (e.g. a chat template or tokenizer merge that rewrites the boundary) raises ValueError.
    """
    dataset: list[tuple[list[int], list[int]]] = []
    skipped = 0
    for idx, r in enumerate(rows):
        prompt_msgs = [
            {"role": "system", "content": r["system"]},
            {"role": "user", "content": r["user"]},
        ]
        full_msgs = prompt_msgs + [{"role": "assistant", "content": r["assistant"]}]
        prompt_str = render_chat(tokenizer, prompt_msgs, add_generation_prompt=True, thinking=thinking)
        full_str = render_chat(tokenizer, full_msgs, add_generation_prompt=False, thinking=thinking)

        p_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
        f_ids = tokenizer(full_str, add_special_tokens=False)["input_ids"]
        if list(f_ids[: len(p_ids)]) != list(p_ids):
            raise ValueError(
                f"SFT example {idx}: the {len(p_ids)} prompt tokens are not a prefix of the {len(f_ids)} full "
                "conversation tokens; refusing to mask labels at a shifted boundary"
            )
        if len(f_ids) <= len(p_ids) + 4 or len(f_ids) > max_seq_len:
            skipped += 1
            continue
        labels = [-100] * len(p_ids) + f_ids[len(p_ids) :]
        dataset.append((f_ids, labels))
    print(f"Tokenized {len(dataset)} examples (skipped {skipped} too-long/empty)", flush=True)
    return dataset


def make_batch(items: list[tuple[list[int], list[int]]], pad_id: int, device):
    import torch

    max_len = max(len(x[0]) for x in items)
    # Round up to multiple of 8 for tensor-core efficiency
    max_len = ((max_len + 7) // 8) * 8
    input_ids = []
    attn_mask = []
    labels = []
    for ids, labs in items:
        pad = max_len - len(ids)
        input_ids.append(ids + [pad_id] * pad)
        attn_mask.append([1] * len(ids) + [0] * pad)
        labels.append(labs + [-100] * pad)
    return (
        torch.tensor(input_ids, dtype=torch.long, device=device),
        torch.tensor(attn_mask, dtype=torch.long, device=device),
        torch.tensor(labels, dtype=torch.long, device=device),
    )


def evaluate_val_loss(model, val_data: list[tuple[list[int], list[int]]], pad_id: int, batch_size: int, device,
                      autocast=None) -> float:
    import contextlib

    import torch

    amp = autocast or contextlib.nullcontext
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for i in range(0, len(val_data), batch_size):
            ids, mask, labs = make_batch(val_data[i : i + batch_size], pad_id, device)
            with amp():
                out = model(input_ids=ids, attention_mask=mask, labels=labs)
            n_tok = int((labs != -100).sum().item())
            total_loss += float(out.loss.item()) * n_tok
            total_tokens += n_tok
    model.train()
    return total_loss / max(1, total_tokens)


def run_benchmark_eval(
    model,
    tokenizer,
    *,
    tag: str,
    model_id: str,
    thinking: str,
    runs_dir: Path,
    results_dir: Path,
    workers: int,
) -> dict:
    import torch

    he_path = REPO_DIR / "data/eval/humaneval_swift.jsonl"
    if not he_path.exists():
        subprocess.run([sys.executable, "-m", "eval.fetch_humaneval_swift"], cwd=str(REPO_DIR), check=True)
    prompts_path = REPO_DIR / "data/eval/baseline_prompts.jsonl"
    if not prompts_path.exists():
        subprocess.run([sys.executable, "-m", "eval.benchmarks", "export"], cwd=str(REPO_DIR), check=True)

    prompts_by_bench: dict[str, list[dict]] = {}
    with open(prompts_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                prompts_by_bench.setdefault(r["benchmark"], []).append(r)

    bench_sampling = {
        ("swifteval", "off"):       {"n": 5, "temp": 0.2, "top_p": 0.95, "top_k": 0},
        ("swifteval", "on"):        {"n": 5, "temp": 0.6, "top_p": 0.95, "top_k": 20},
        ("humaneval_swift", "off"): {"n": 1, "temp": 0.0, "top_p": 1.0,  "top_k": 0},
        ("humaneval_swift", "on"):  {"n": 1, "temp": 0.6, "top_p": 0.95, "top_k": 20},
    }
    max_new_tokens = 2048 if thinking == "on" else 1024
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    n_params_b = sum(p.numel() for p in model.parameters()) / 1e9
    if thinking == "on":
        batch_size = 8 if vram_gb >= 35 else 4
    elif n_params_b >= 2.5:
        batch_size = 16 if vram_gb >= 35 else 8
    elif n_params_b >= 1.2:
        batch_size = 24 if vram_gb >= 35 else 12
    else:
        batch_size = 32 if vram_gb >= 35 else 16

    model.eval()
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = True
    tokenizer.padding_side = "left"

    out_rows = []
    for bench, prompts in prompts_by_bench.items():
        cfg = bench_sampling[(bench, thinking)]
        n_samples, temp, top_p, top_k = cfg["n"], cfg["temp"], cfg["top_p"], cfg["top_k"]
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)

        jobs = [
            (
                p["problem_id"],
                k,
                render_chat(
                    tokenizer,
                    [{"role": "system", "content": p["system"]}, {"role": "user", "content": p["user"]}],
                    add_generation_prompt=True,
                    thinking=thinking,
                ),
            )
            for p in prompts
            for k in range(n_samples)
        ]
        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": temp > 0,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
        if temp > 0:
            gen_kwargs["temperature"] = temp
            gen_kwargs["top_p"] = top_p
            if top_k > 0:
                gen_kwargs["top_k"] = top_k

        t_b = time.time()
        bench_rows = []
        idx_pos = 0
        cur_bs = batch_size
        while idx_pos < len(jobs):
            batch = jobs[idx_pos : idx_pos + cur_bs]
            try:
                enc = tokenizer([j[2] for j in batch], return_tensors="pt", padding=True).to(model.device)
                in_len = enc["input_ids"].shape[1]
                with torch.no_grad():
                    out_ids = model.generate(**enc, **gen_kwargs)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if cur_bs == 1:
                    raise
                cur_bs = max(1, cur_bs // 2)
                print(f"  [OOM] eval batch_size -> {cur_bs} for {tag}", flush=True)
                continue
            for idx, (pid, k, _) in enumerate(batch):
                gen_ids = out_ids[idx][in_len:]
                raw = tokenizer.decode(gen_ids, skip_special_tokens=False)
                for tok in (tokenizer.eos_token, tokenizer.pad_token, "<|im_end|>", "<|endoftext|>", "<|im_start|>"):
                    if tok:
                        raw = raw.replace(tok, "")
                bench_rows.append({
                    "tag": tag,
                    "model_id": model_id,
                    "thinking": thinking,
                    "benchmark": bench,
                    "problem_id": pid,
                    "sample": k,
                    "text": raw.strip(),
                    "gen_tokens": int((gen_ids != tokenizer.pad_token_id).sum().item()),
                    "temp": temp,
                    "top_p": top_p,
                    "top_k": top_k,
                    "max_new_tokens": max_new_tokens,
                    "seed": 42,
                })
            idx_pos += len(batch)
        secs = round(time.time() - t_b, 2)
        for r in bench_rows:
            r["bench_gen_seconds"] = secs
        out_rows.extend(bench_rows)
        print(f"  Generated [{tag} | {bench}]: {len(bench_rows)} samples in {secs:.1f}s", flush=True)

    runs_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    run_jsonl = runs_dir / f"{tag}.jsonl"
    with open(run_jsonl, "w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    swiftly_bin = Path.home() / ".local/share/swiftly/bin"
    env = os.environ.copy()
    if (swiftly_bin / "swift").exists():
        env["PATH"] = f"{swiftly_bin}:{env.get('PATH', '')}"

    summary_md = results_dir / f"{tag}_summary.md"
    p = subprocess.run(
        [
            sys.executable, "-u", "-m", "eval.score", str(run_jsonl),
            "--backend", "colab",
            "--workers", str(workers),
            "--out-dir", str(results_dir),
            "--summary", str(summary_md),
        ],
        cwd=str(REPO_DIR),
        env=env,
    )
    if p.returncode != 0:
        raise RuntimeError(f"eval.score failed ({p.returncode})")
    print("\n" + summary_md.read_text(encoding="utf-8"), flush=True)
    rep = json.loads((results_dir / f"{tag}.json").read_text(encoding="utf-8"))
    se = rep.get("benchmarks", {}).get("swifteval", {})
    he = rep.get("benchmarks", {}).get("humaneval_swift", {})
    pad = " " * 55
    print(
        f"{pad}[SCORED] {tag}: SE p@1={se.get('pass_at_1', 0)*100:.1f}% "
        f"p@5={se.get('pass_at_5', 0)*100:.1f}% comp={se.get('compile_rate', 0)*100:.1f}% | "
        f"HE p@1={he.get('pass_at_1', 0)*100:.1f}% comp={he.get('compile_rate', 0)*100:.1f}%",
        flush=True,
    )
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--tag", default="sft-v1")
    ap.add_argument("--thinking", choices=["off", "on"], default="off")
    ap.add_argument("--data-dir", type=Path, default=Path("/content/swift_data"))
    ap.add_argument("--ckpt-dir", type=Path, default=Path("/content/checkpoints/sft"))
    ap.add_argument("--results-dir", type=Path, default=Path("/content/results"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--lora", action="store_true", help="Train high-rank bf16 LoRA adapters and save merged bf16 checkpoints (fits 3B on 22 GB L4).")
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lora-alpha", type=float, default=128.0)
    ap.add_argument("--lora-dropout", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=min(8, max(2, os.cpu_count() or 4)))
    ap.add_argument("--backup-dir", type=Path, default=None, help="Optional Google Drive directory to mirror best checkpoint & results.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--loss-weighting", choices=["token", "micro_batch"], default="token",
                    help="token: every label token in an optimizer step weighs the same. micro_batch: the historical "
                         "equal weight per micro-batch (underweights long answers); use only to reproduce old runs.")
    ap.add_argument("--state-dir", type=Path, default=None, help="Resumable training state (default: <ckpt-dir>/state).")
    ap.add_argument("--save-every-steps", type=int, default=50,
                    help="Save resumable state every N optimizer steps; it is always saved at each epoch end (0 = epoch ends only).")
    ap.add_argument("--resume", choices=["auto", "never", "require"], default="auto",
                    help="auto: resume from a matching saved state if present; never: start over; require: fail without one.")
    ap.add_argument("--precision", choices=PRECISION_CHOICES, default="auto",
                    help="auto: fp32_master_bf16 when its static footprint fits the GPU, else bf16_kahan. "
                         "bf16_pure: the v3 full-bf16 AdamW (discards most small updates); use only to reproduce v3. "
                         "LoRA always trains fp32 adapters on a bf16 base (auto/bf16_pure).")
    ap.add_argument("--save-fp32-weights", choices=["auto", "always", "never"], default="auto",
                    help=f"Also save fp32 master weights as {FP32_WEIGHTS_FILE} in each checkpoint (for fp32 soups). "
                         "auto: with fp32_master_bf16; always: also bf16_kahan.")
    args = ap.parse_args()
    state_dir = args.state_dir or args.ckpt_dir / "state"

    import torch
    from transformers import AutoTokenizer

    assert torch.cuda.is_available(), "CUDA GPU required!"
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    random.seed(args.seed)

    device = torch.device("cuda")
    bf16_ok = torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16_ok else torch.float16
    mode_str = f"LoRA r={args.lora_r}/a={args.lora_alpha:g}" if args.lora else "Full"
    print(f"=== Phase 2 {mode_str} SFT: {args.base_model} ({dtype}) -> {args.tag} ===", flush=True)

    train_rows = [json.loads(l) for l in open(args.data_dir / "sft_train.jsonl", encoding="utf-8") if l.strip()]
    val_rows = [json.loads(l) for l in open(args.data_dir / "sft_val.jsonl", encoding="utf-8") if l.strip()]
    print(f"Loaded SFT data: {len(train_rows)} train, {len(val_rows)} val", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_data = tokenize_sft_examples(train_rows, tokenizer, thinking=args.thinking, max_seq_len=args.max_seq_len)
    val_data = tokenize_sft_examples(val_rows, tokenizer, thinking=args.thinking, max_seq_len=args.max_seq_len)

    model = load_base_model(args.base_model, load_dtype_for(args.precision, lora=args.lora, low_dtype=dtype))
    n_params = sum(p.numel() for p in model.parameters())
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    try:
        precision = resolve_precision(args.precision, lora=args.lora, n_params=n_params, vram_gb=vram_gb,
                                      bf16_ok=bf16_ok)
    except ValueError as e:
        raise SystemExit(str(e))
    cast_parameters_(model, train_dtype(precision, dtype))
    model = model.to(device)
    amp = autocast_factory(precision, device)
    save_fp32 = want_fp32_weights(args.save_fp32_weights, precision)
    if args.lora:
        n_wrapped, n_trainable = apply_lora(model, r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout)
        n_total = sum(p.numel() for p in model.parameters())
        print(
            f"Applied LoRA to {n_wrapped} linear layers: {n_trainable / 1e6:.1f}M / {n_total / 1e6:.1f}M "
            f"trainable ({100.0 * n_trainable / max(1, n_total):.2f}%)",
            flush=True,
        )
    else:
        print(f"Model parameters: {n_params / 1e6:.1f}M (100% trainable) | precision={precision} "
              f"(static ~{static_footprint_gb(precision, n_params):.1f} GB of {vram_gb:.1f} GB) | "
              f"fp32 weights saved: {save_fp32}", flush=True)

    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    enable_grad_checkpointing(model)

    opt_params = trainable_parameters(model)
    optimizer = make_optimizer(precision, opt_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    steps_per_epoch = math.ceil(len(train_data) / (args.micro_batch * args.grad_accum))
    total_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = max(1, int(0.06 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_dir = args.ckpt_dir / "best"
    eff_batch = args.micro_batch * args.grad_accum
    # Everything that changes the training trajectory. A saved state from a different configuration is refused.
    run_fp = fingerprint({
        "kind": "sft", "base_model": str(args.base_model),
        "sft_train_sha256": file_sha256(args.data_dir / "sft_train.jsonl"),
        "sft_val_sha256": file_sha256(args.data_dir / "sft_val.jsonl"),
        "precision": precision,
        **{k: getattr(args, k) for k in RUN_FP_ARGS},
    })
    backup_state = args.backup_dir / "state" / f"{args.ckpt_dir.name}_{state_dir.name}" if args.backup_dir else None
    backup_best = args.backup_dir / "checkpoints" / args.ckpt_dir.name / "best" if args.backup_dir else None
    if args.resume != "never" and restore_from_backup(state_dir, backup_state):
        print(f"Restored saved SFT state from {backup_state}", flush=True)
    loaded = None if args.resume == "never" else load_train_state(state_dir, expected_fingerprint=run_fp,
                                                                     loader=torch_loader)
    if args.resume == "require" and loaded is None:
        raise SystemExit(f"--resume require: no complete saved state in {state_dir}")
    if loaded is not None:
        tensors, meta = loaded
        restore_trainable(model, tensors["trainable"])
        optimizer.load_state_dict(tensors["optimizer"])
        scheduler.load_state_dict(tensors["scheduler"])
        set_torch_rng_state(tensors["torch_rng"])
        start_epoch, start_pos = int(meta["epoch"]), int(meta["batch_start"])
        global_step, running_loss = int(meta["global_step"]), float(meta["running_loss"])
        best_val, history = float(meta["best_val"]), meta["history"]
        best_saved = bool(meta.get("best_saved", bool(history) and best_val < float(history[0]["val_loss"])))
        if best_saved and resolve_checkpoint_dir(best_dir) is None and restore_from_backup(best_dir, backup_best):
            print(f"Restored saved SFT best checkpoint from {backup_best}", flush=True)
        t0 = time.time() - float(meta["elapsed_s"])
        print(f"Resumed SFT from {state_dir}: epoch {start_epoch}, step {global_step}/{total_steps}", flush=True)
    else:
        init_val = evaluate_val_loss(model, val_data, tokenizer.pad_token_id, args.micro_batch, device, autocast=amp)
        print(f"Initial val_loss (epoch 0): {init_val:.4f}", flush=True)
        best_val = init_val
        best_saved = False
        history = [{"epoch": 0, "val_loss": round(init_val, 4)}]
        start_epoch, start_pos, global_step, running_loss = 1, 0, 0, 0.0
        t0 = time.time()

    def _save_state(epoch_next: int, pos_next: int, run_loss: float) -> None:
        save_train_state(
            state_dir,
            tensors={"trainable": trainable_state(model), "optimizer": optimizer.state_dict(),
                     "scheduler": scheduler.state_dict(), "torch_rng": torch_rng_state()},
            meta={"kind": "sft", "fingerprint": run_fp, "epoch": epoch_next, "batch_start": pos_next,
                  "global_step": global_step, "running_loss": run_loss, "best_val": best_val,
                  "best_saved": best_saved, "history": history, "elapsed_s": time.time() - t0},
            saver=torch_saver,
        )
        msg = f"saved state (epoch {epoch_next}, step {global_step}) to {state_dir}"
        if args.backup_dir:
            _, mmsg = safe_mirror(state_dir, backup_state)
            msg += f"; {mmsg}"
        print(f"  [state] {msg}", flush=True)

    def _save_model(dst: Path) -> None:
        adapters = lora_adapter_state(model) if args.lora else None
        master = fp32_master_state(model, optimizer) if save_fp32 else None

        def build(tmp: Path) -> None:
            if args.lora:
                save_merged_pretrained(model, tmp)
            else:
                save_bf16_pretrained(model, tmp, dtype)  # deployment weights stay bf16 whatever the precision
            tokenizer.save_pretrained(tmp)
            if adapters is not None:
                torch.save(adapters, tmp / "lora_adapters_fp32.pt")
            if master is not None:
                save_fp32_weights(master, tmp / FP32_WEIGHTS_FILE, precision=precision)

        atomic_write_dir(dst, build)

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        # Same order as the historical in-place reshuffle each epoch, but reproducible from the epoch number alone.
        epoch_data = [train_data[i] for i in epoch_order(len(train_data), args.seed, epoch)]
        optimizer.zero_grad(set_to_none=True)
        first = start_pos if epoch == start_epoch else 0
        if epoch != start_epoch:
            running_loss = 0.0

        for batch_start in range(first, len(epoch_data), eff_batch):
            chunk = epoch_data[batch_start : batch_start + eff_batch]
            subs = [chunk[i : i + args.micro_batch] for i in range(0, len(chunk), args.micro_batch)]
            weights = micro_batch_weights(
                [sum(shifted_label_count(labs) for _, labs in sub) for sub in subs], args.loss_weighting)
            step_loss = 0.0
            for sub, w in zip(subs, weights):
                ids, mask, labs = make_batch(sub, tokenizer.pad_token_id, device)
                with amp():
                    out = model(input_ids=ids, attention_mask=mask, labels=labs)
                loss = out.loss.float() * w  # token mode: the step loss is the token mean over the whole step
                loss.backward()
                step_loss += float(loss.item())

            torch.nn.utils.clip_grad_norm_(opt_params, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            running_loss += step_loss
            if (args.save_every_steps > 0 and global_step % args.save_every_steps == 0
                    and batch_start + eff_batch < len(epoch_data)):
                _save_state(epoch, batch_start + eff_batch, running_loss)

            if global_step % 10 == 0 or global_step == total_steps:
                cur_lr = scheduler.get_last_lr()[0]
                print(
                    f"  [ep {epoch}/{args.epochs} | step {global_step}/{total_steps}] "
                    f"loss={step_loss:.4f} lr={cur_lr:.2e} ({(time.time() - t0) / 60:.1f}m)",
                    flush=True,
                )

        val_loss = evaluate_val_loss(model, val_data, tokenizer.pad_token_id, args.micro_batch, device,
                                     autocast=amp)
        avg_train = running_loss / max(1, steps_per_epoch)
        print(f"Epoch {epoch} complete: train_loss={avg_train:.4f}, val_loss={val_loss:.4f}", flush=True)
        history.append({"epoch": epoch, "train_loss": round(avg_train, 4), "val_loss": round(val_loss, 4)})
        if val_loss < best_val:
            best_val = val_loss
            _save_model(best_dir)
            best_saved = True
            msg = f"  -> Saved new best checkpoint ({best_val:.4f}) to {best_dir}"
            if backup_best is not None:
                _, mmsg = safe_mirror(best_dir, backup_best)
                msg += f"; {mmsg}"
            print(msg, flush=True)
        _save_state(epoch + 1, 0, 0.0)

    final_dir = args.ckpt_dir / "final"
    _save_model(final_dir)

    # Load best checkpoint for evaluation if saved (resolve atomic swap fallback .old if needed)
    resolved_best = resolve_checkpoint_dir(best_dir)
    resolved_final = resolve_checkpoint_dir(final_dir) or final_dir
    eval_dir = resolved_best if resolved_best is not None else resolved_final
    eval_name = "best" if resolved_best is not None else "final"
    print(f"\nEvaluating checkpoint {eval_dir} on SwiftEval-25 & HumanEval-Swift...", flush=True)
    del model, opt_params, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()

    eval_model = load_base_model(str(eval_dir), dtype).to(device)
    rep = run_benchmark_eval(
        eval_model,
        tokenizer,
        tag=args.tag,
        model_id=f"{args.base_model}::SFT({eval_name})",
        thinking=args.thinking,
        runs_dir=Path("/content/sft_runs"),
        results_dir=args.results_dir,
        workers=args.workers,
    )
    rep["sft_history"] = history
    rep["sft_loss_weighting"] = args.loss_weighting
    rep["precision"] = precision
    rep["sft_elapsed_min"] = round((time.time() - t0) / 60, 2)
    if args.lora:
        rep["lora"] = {"r": args.lora_r, "alpha": args.lora_alpha, "dropout": args.lora_dropout}
    (args.results_dir / f"{args.tag}.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")

    if args.backup_dir:
        res_dst = args.backup_dir / "results"
        res_dst.mkdir(parents=True, exist_ok=True)
        for name in (f"{args.tag}.json", f"{args.tag}_summary.md"):
            p = args.results_dir / name
            if p.exists():
                shutil.copy2(p, res_dst / name)
        ckpt_dst = args.backup_dir / "checkpoints" / args.ckpt_dir.name / eval_name
        ok, msg = safe_mirror(eval_dir, ckpt_dst)
        print(("" if ok else "[WARN] ") + msg + ("" if ok else f"; checkpoint kept at {eval_dir}"), flush=True)

    print("PHASE2_SFT_DONE", flush=True)


if __name__ == "__main__":
    main()
