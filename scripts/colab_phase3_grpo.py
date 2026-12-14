"""Phase 3: Compiler-in-the-Loop GRPO (RLVR) with Swift 6.4 Verification Rewards.

Trains a sub-1B Swift SFT checkpoint using Group Relative Policy Optimization (GRPO)
with live Swift 6.4 compilation and unit-test execution rewards:
  - -0.10: missing/empty code block
  -  0.00: fails `swiftc` compilation
  - +0.25: compiles cleanly in Swift 6.4 (`swiftc` exit 0)
  - +1.00: compiles cleanly AND passes all unit tests

Pure PyTorch + transformers (no trl/datasets conflicts), memory-safe on L4 (22 GB) and A100.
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
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from eval.benchmarks import (
    assemble_humaneval_swift,
    code_mentions_marker,
    extract_code,
    marker_passed,
    new_pass_marker,
)
from eval.sandbox import LocalCompilePool, cleanup_job, run_binary_local, swift_version
from scripts.colab_phase1_data import assemble_unit_test_swift
from scripts.colab_phase2_sft import load_base_model, render_chat, run_benchmark_eval
from scripts.colab_round2_data import has_redeclaration
from scripts.lora_utils import (
    apply_lora,
    disable_lora,
    enable_grad_checkpointing,
    merge_lora_inplace,
    trainable_parameters,
)
from scripts.train_state import (
    atomic_write_dir,
    file_sha256,
    fingerprint,
    indices_to_queue,
    load_train_state,
    lora_adapter_state,
    restore_from_backup,
    python_rng_state,
    queue_to_indices,
    restore_trainable,
    safe_mirror,
    save_train_state,
    set_python_rng_state,
    set_torch_rng_state,
    torch_loader,
    torch_rng_state,
    torch_saver,
    trainable_state,
)

FLAGS_SWIFT5 = ("-swift-version", "5", "-Onone")


def score_rollout(
    pool: LocalCompilePool,
    item: dict,
    completion: str,
    *,
    compile_reward: float = 0.15,
) -> tuple[float, str]:
    """Return (reward, status_label) for a single Swift completion."""
    has_fence = "```" in completion
    code = extract_code(completion)
    if not code.strip():
        return -0.15, "empty"

    ctx = item.get("context", "")
    if ctx and has_redeclaration(ctx, code):
        return -0.25, "redeclaration"
    if code_mentions_marker(code):
        return -0.25, "marker_in_code"  # penalize reward-hacking attempts like redeclaration

    # A per-rollout secret marker, printed only after the tests: printing a fixed public marker and exiting early
    # (or beside failing tests) can no longer earn the pass reward.
    marker = new_pass_marker()
    if item["kind"] == "multipl_e":
        source = assemble_humaneval_swift(item["problem"], code, marker=marker)
    else:
        source = assemble_unit_test_swift(code, item["tests"], context=ctx, marker=marker)

    c = pool.compile(source, flags=FLAGS_SWIFT5)
    try:
        if not c.ok:
            return (0.0 if has_fence else -0.05), "compile_error"
        res = run_binary_local(c.job_dir, run_timeout_s=5)
        if res.status == "ok" and marker_passed(res.stdout, marker):
            return 1.0, "pass"
        return compile_reward, "compiled_only"
    finally:
        cleanup_job(c.job_dir)


def sequence_token_logprobs(model, full_ids, prompt_len: int):
    """Return per-token log-probabilities for completion tokens [prompt_len:]."""
    import torch
    import torch.nn.functional as F

    attn_mask = torch.ones_like(full_ids)
    logits = model(input_ids=full_ids, attention_mask=attn_mask).logits[:, prompt_len - 1 : -1, :]
    target = full_ids[:, prompt_len:]
    log_probs = F.log_softmax(logits.float(), dim=-1)
    token_lp = log_probs.gather(dim=-1, index=target.unsqueeze(-1)).squeeze(-1)
    return token_lp.squeeze(0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft-ckpt", type=Path, required=True, help="Path to SFT checkpoint dir (or HF model ID).")
    ap.add_argument("--tag", default="grpo-v1")
    ap.add_argument("--thinking", choices=["off", "on"], default="off")
    ap.add_argument("--rl-data", type=Path, default=Path("/content/swift_data/rl_problems.jsonl"))
    ap.add_argument("--out-ckpt", type=Path, default=Path("/content/checkpoints/grpo"))
    ap.add_argument("--results-dir", type=Path, default=Path("/content/results"))
    ap.add_argument("--steps", type=int, default=80, help="Number of GRPO optimization steps.")
    ap.add_argument("--prompts-per-step", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warmup-steps", type=int, default=3, help="Linear LR warmup steps to prevent step-1 KL spikes.")
    ap.add_argument("--max-kl", type=float, default=0.15, help="Skip extra PPO epochs on a step if KL exceeds this threshold (<=0 disables).")
    ap.add_argument("--kl-beta", type=float, default=0.015)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--compile-reward", type=float, default=0.15)
    ap.add_argument("--max-new-tokens", type=int, default=768)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--lora", action="store_true", help="Train LoRA adapters on top of frozen SFT base (disable_lora gives exact ref_model at zero extra VRAM).")
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lora-alpha", type=float, default=128.0)
    ap.add_argument("--workers", type=int, default=min(8, max(2, os.cpu_count() or 4)))
    ap.add_argument("--context-ratio", type=float, default=0.40, help="Target fraction of context-given RL tasks per step when both pools exist.")
    ap.add_argument("--offload-ref", choices=["auto", "always", "never"], default="auto", help="Keep frozen ref_model on CPU except during ref logprob forward pass (saves 3-6 GB VRAM for 1.5B/3B).")
    ap.add_argument("--backup-dir", type=Path, default=None, help="Optional Google Drive directory to mirror checkpoint and results.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--state-dir", type=Path, default=None, help="Resumable training state (default: <out-ckpt>_state).")
    ap.add_argument("--save-every", type=int, default=10, help="Save resumable state every N steps and at the last step (0 disables).")
    ap.add_argument("--resume", choices=["auto", "never", "require"], default="auto",
                    help="auto: resume from a matching saved state if present; never: start over; require: fail without one.")
    args = ap.parse_args()
    state_dir = args.state_dir or args.out_ckpt.with_name(f"{args.out_ckpt.name}_state")

    import torch
    from transformers import AutoTokenizer

    assert torch.cuda.is_available(), "CUDA GPU required!"
    swiftly_bin = Path.home() / ".local/share/swiftly/bin"
    if (swiftly_bin / "swift").exists() and str(swiftly_bin) not in os.environ.get("PATH", ""):
        os.environ["PATH"] = f"{swiftly_bin}:{os.environ['PATH']}"
    print("Swift toolchain:", swift_version(backend="colab"), flush=True)

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    rng = random.Random(args.seed)

    device = torch.device("cuda")
    bf16_ok = torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16_ok else torch.float16

    rl_problems = [json.loads(l) for l in open(args.rl_data, encoding="utf-8") if l.strip()]
    assert rl_problems, f"No RL problems in {args.rl_data}"
    ctx_pool = [p for p in rl_problems if p.get("context", "").strip()]
    algo_pool = [p for p in rl_problems if not p.get("context", "").strip()]
    print(
        f"=== Phase 3 GRPO (RLVR): {args.sft_ckpt} | {len(rl_problems)} RL problems "
        f"(ctx={len(ctx_pool)}, algo={len(algo_pool)}, target_ctx_ratio={args.context_ratio:.2f}) | {args.steps} steps ===",
        flush=True,
    )

    def _next_from(pool_list: list[dict], queue_buf: list[dict]) -> dict:
        if not queue_buf:
            queue_buf.extend(pool_list)
            rng.shuffle(queue_buf)
        return queue_buf.pop()

    ctx_q: list[dict] = []
    algo_q: list[dict] = []
    all_q: list[dict] = []
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)

    tokenizer = AutoTokenizer.from_pretrained(str(args.sft_ckpt), trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    policy = load_base_model(str(args.sft_ckpt), dtype).to(device)
    n_params_b = sum(p.numel() for p in policy.parameters()) / 1e9
    if args.lora:
        n_wrapped, n_trainable = apply_lora(policy, r=args.lora_r, alpha=args.lora_alpha, dropout=0.0)
        offload_ref = False
        ref_model = None
        if n_params_b >= 2.5:
            gen_chunk = 16 if vram_gb >= 35 else 8
        elif n_params_b >= 1.2:
            gen_chunk = 24 if vram_gb >= 35 else 12
        else:
            gen_chunk = 32 if vram_gb >= 35 else 16
        print(
            f"Policy: {n_params_b:.2f}B params (LoRA r={args.lora_r}/a={args.lora_alpha:g}, "
            f"{n_wrapped} layers, {n_trainable / 1e6:.1f}M trainable) | VRAM={vram_gb:.1f} GB | "
            f"gen_chunk={gen_chunk} | ref=shared_base(disable_lora)",
            flush=True,
        )
    else:
        offload_ref = (args.offload_ref == "always") or (
            args.offload_ref == "auto" and (vram_gb < 35 or n_params_b >= 1.2)
        )
        if n_params_b >= 2.5:
            gen_chunk = 10 if vram_gb >= 35 else 5
        elif n_params_b >= 1.2:
            gen_chunk = 20 if vram_gb >= 35 else 8
        else:
            gen_chunk = 32 if vram_gb >= 35 else 16

        ref_model = load_base_model(str(args.sft_ckpt), dtype)
        if not offload_ref:
            ref_model = ref_model.to(device)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)
        print(
            f"Policy: {n_params_b:.2f}B params | VRAM={vram_gb:.1f} GB | gen_chunk={gen_chunk} | offload_ref={offload_ref}",
            flush=True,
        )

    opt_params = trainable_parameters(policy)
    try:
        optimizer = torch.optim.AdamW(opt_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    except Exception:
        optimizer = torch.optim.AdamW(opt_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

    warmup_steps = max(0, min(args.warmup_steps, args.steps))

    def _grpo_lr_lambda(step_idx: int) -> float:
        if warmup_steps > 0 and step_idx < warmup_steps:
            return float(step_idx + 1) / float(warmup_steps)
        denom = max(1, args.steps - warmup_steps)
        progress = min(1.0, float(step_idx - warmup_steps) / float(denom))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _grpo_lr_lambda)

    # Everything that changes the training trajectory. A saved state from a different configuration is refused.
    run_fp = fingerprint({
        "kind": "grpo", "sft_ckpt": str(args.sft_ckpt), "rl_data_sha256": file_sha256(args.rl_data),
        **{k: getattr(args, k) for k in ("thinking", "steps", "prompts_per_step", "group_size", "lr", "warmup_steps",
                                         "max_kl", "kl_beta", "clip_eps", "ppo_epochs", "compile_reward",
                                         "max_new_tokens", "temp", "lora", "lora_r", "lora_alpha", "context_ratio",
                                         "seed")},
    })
    logs = []
    start_step = 0
    elapsed_before = 0.0
    backup_state = args.backup_dir / "state" / state_dir.name if args.backup_dir else None
    if args.resume != "never" and restore_from_backup(state_dir, backup_state):
        print(f"Restored saved GRPO state from {backup_state}", flush=True)
    loaded = None if args.resume == "never" else load_train_state(state_dir, expected_fingerprint=run_fp,
                                                                     loader=torch_loader)
    if args.resume == "require" and loaded is None:
        raise SystemExit(f"--resume require: no complete saved state in {state_dir}")
    if loaded is not None:
        tensors, meta = loaded
        restore_trainable(policy, tensors["trainable"])
        optimizer.load_state_dict(tensors["optimizer"])
        scheduler.load_state_dict(tensors["scheduler"])
        set_torch_rng_state(tensors["torch_rng"])
        set_python_rng_state(rng, meta["python_rng"])
        ctx_q[:] = indices_to_queue(meta["ctx_q"], rl_problems)
        algo_q[:] = indices_to_queue(meta["algo_q"], rl_problems)
        all_q[:] = indices_to_queue(meta["all_q"], rl_problems)
        logs = meta["logs"]
        start_step = int(meta["step"])
        gen_chunk = int(meta["gen_chunk"])
        elapsed_before = float(meta["elapsed_s"])
        print(f"Resumed GRPO from {state_dir} after step {start_step}/{args.steps}", flush=True)
    t0 = time.time() - elapsed_before

    def _save_state(step_done: int) -> None:
        if args.save_every <= 0 or not (step_done % args.save_every == 0 or step_done == args.steps):
            return
        save_train_state(
            state_dir,
            tensors={"trainable": trainable_state(policy), "optimizer": optimizer.state_dict(),
                     "scheduler": scheduler.state_dict(), "torch_rng": torch_rng_state()},
            meta={"kind": "grpo", "fingerprint": run_fp, "step": step_done, "python_rng": python_rng_state(rng),
                  "ctx_q": queue_to_indices(ctx_q, rl_problems), "algo_q": queue_to_indices(algo_q, rl_problems),
                  "all_q": queue_to_indices(all_q, rl_problems), "logs": logs, "gen_chunk": gen_chunk,
                  "elapsed_s": time.time() - t0},
            saver=torch_saver,
        )
        msg = f"saved state at step {step_done} to {state_dir}"
        if args.backup_dir:
            _, mmsg = safe_mirror(state_dir, backup_state)
            msg += f"; {mmsg}"
        print(f"  [state] {msg}", flush=True)

    with LocalCompilePool(workers=args.workers) as pool:
        for step in range(start_step + 1, args.steps + 1):
            if ctx_pool and algo_pool and 0.0 < args.context_ratio < 1.0:
                n_ctx = max(1, min(args.prompts_per_step - 1, round(args.prompts_per_step * args.context_ratio)))
                n_algo = args.prompts_per_step - n_ctx
                batch_probs = [_next_from(ctx_pool, ctx_q) for _ in range(n_ctx)] + [
                    _next_from(algo_pool, algo_q) for _ in range(n_algo)
                ]
                rng.shuffle(batch_probs)
            else:
                batch_probs = [_next_from(rl_problems, all_q) for _ in range(args.prompts_per_step)]
            rendered_prompts = [
                render_chat(
                    tokenizer,
                    [{"role": "system", "content": p["system"]}, {"role": "user", "content": p["user"]}],
                    add_generation_prompt=True,
                    thinking=args.thinking,
                )
                for p in batch_probs
            ]

            # 1. Rollout G completions per prompt
            policy.eval()
            if hasattr(policy, "gradient_checkpointing_disable"):
                policy.gradient_checkpointing_disable()
            if hasattr(policy.config, "use_cache"):
                policy.config.use_cache = True
            tokenizer.padding_side = "left"

            expanded_prompts = [rp for rp in rendered_prompts for _ in range(args.group_size)]
            expanded_probs = [p for p in batch_probs for _ in range(args.group_size)]

            # Generate in VRAM-safe chunks with automatic OOM halving
            rollout_prompt_ids: list[list[int]] = []
            rollout_comp_ids: list[list[int]] = []
            rollout_texts: list[str] = []
            gs = 0
            while gs < len(expanded_prompts):
                sub_p = expanded_prompts[gs : gs + gen_chunk]
                try:
                    enc = tokenizer(sub_p, return_tensors="pt", padding=True).to(device)
                    in_len = enc["input_ids"].shape[1]
                    with torch.no_grad():
                        out_ids = policy.generate(
                            **enc,
                            max_new_tokens=args.max_new_tokens,
                            do_sample=True,
                            temperature=args.temp,
                            top_p=0.95,
                            pad_token_id=tokenizer.pad_token_id,
                            eos_token_id=tokenizer.eos_token_id,
                        )
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if gen_chunk == 1:
                        raise
                    gen_chunk = max(1, gen_chunk // 2)
                    print(f"  [OOM] GRPO gen_chunk -> {gen_chunk}", flush=True)
                    continue
                for i in range(len(sub_p)):
                    # Trim left-padding from prompt using attention_mask (safe even if pad_token == eos_token)
                    p_ids = [
                        int(x)
                        for x, m in zip(enc["input_ids"][i].tolist(), enc["attention_mask"][i].tolist())
                        if m == 1
                    ]
                    raw_comp = out_ids[i][in_len:].tolist()
                    comp_ids = []
                    for tok in raw_comp:
                        comp_ids.append(int(tok))
                        if tok == tokenizer.eos_token_id:
                            break
                    if not comp_ids:
                        comp_ids = [tokenizer.eos_token_id]
                    rollout_prompt_ids.append(p_ids)
                    rollout_comp_ids.append(comp_ids)
                    txt = tokenizer.decode(comp_ids, skip_special_tokens=True)
                    rollout_texts.append(txt)
                gs += len(sub_p)

            # 2. Parallel Swift 6.4 compiler + unit-test reward scoring
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                scored = list(
                    ex.map(
                        lambda pair: score_rollout(pool, pair[0], pair[1], compile_reward=args.compile_reward),
                        zip(expanded_probs, rollout_texts),
                    )
                )

            rewards = [s[0] for s in scored]
            statuses = [s[1] for s in scored]
            pass_rate = sum(1 for st in statuses if st == "pass") / len(statuses)
            comp_rate = sum(1 for st in statuses if st in ("pass", "compiled_only")) / len(statuses)
            mean_rew = sum(rewards) / len(rewards)
            ctx_flags = [bool(p.get("context", "").strip()) for p in expanded_probs]
            n_ctx_r = sum(ctx_flags)
            n_alg_r = len(ctx_flags) - n_ctx_r
            ctx_pass = sum(1 for st, cf in zip(statuses, ctx_flags) if cf and st == "pass") / max(1, n_ctx_r)
            alg_pass = sum(1 for st, cf in zip(statuses, ctx_flags) if (not cf) and st == "pass") / max(1, n_alg_r)

            # 3. Compute group-relative advantages
            advantages: list[float] = []
            active_groups = 0
            for g_idx in range(args.prompts_per_step):
                grp_r = rewards[g_idx * args.group_size : (g_idx + 1) * args.group_size]
                mu = sum(grp_r) / len(grp_r)
                var = sum((x - mu) ** 2 for x in grp_r) / len(grp_r)
                std = math.sqrt(var)
                if std < 1e-5:
                    advantages.extend([0.0] * args.group_size)
                else:
                    active_groups += 1
                    advantages.extend([max(-3.0, min(3.0, (x - mu) / (std + 1e-6))) for x in grp_r])

            active_indices = [i for i, a in enumerate(advantages) if abs(a) > 1e-6 and len(rollout_comp_ids[i]) > 1]
            if not active_indices:
                scheduler.step()
                print(
                    f"  [step {step:03d}/{args.steps}] SKIP (0 active groups) | "
                    f"rew={mean_rew:.3f} compile={comp_rate:.1%} pass={pass_rate:.1%} ({(time.time() - t0) / 60:.1f}m)",
                    flush=True,
                )
                logs.append({"step": step, "rew": round(mean_rew, 4), "compile": round(comp_rate, 4), "pass": round(pass_rate, 4), "active": 0})
                _save_state(step)
                continue

            # 4. Precompute old policy logprobs, then frozen ref logprobs (with optional CPU offload)
            ref_lps = []
            old_lps = []
            full_seqs = []
            p_lens = []
            with torch.no_grad():
                for idx in active_indices:
                    p_ids = rollout_prompt_ids[idx]
                    c_ids = rollout_comp_ids[idx]
                    seq = torch.tensor([p_ids + c_ids], dtype=torch.long, device=device)
                    full_seqs.append(seq)
                    p_lens.append(len(p_ids))
                    old_lps.append(sequence_token_logprobs(policy, seq, len(p_ids)).detach())

                if args.lora:
                    with disable_lora(policy):
                        for seq, p_len in zip(full_seqs, p_lens):
                            ref_lps.append(sequence_token_logprobs(policy, seq, p_len).detach())
                else:
                    if offload_ref:
                        ref_model.to(device)
                    for seq, p_len in zip(full_seqs, p_lens):
                        ref_lps.append(sequence_token_logprobs(ref_model, seq, p_len).detach())
                    if offload_ref:
                        ref_model.to("cpu")
                        torch.cuda.empty_cache()

            # 5. GRPO policy update (multi-epoch PPO clip with gradient checkpointing)
            policy.train()
            if hasattr(policy.config, "use_cache"):
                policy.config.use_cache = False
            enable_grad_checkpointing(policy)

            total_kl = 0.0
            total_loss_val = 0.0
            n_act = len(active_indices)
            for _ppo_ep in range(max(1, args.ppo_epochs)):
                optimizer.zero_grad(set_to_none=True)
                ep_kl = 0.0
                ep_loss = 0.0
                for k_i, idx in enumerate(active_indices):
                    adv = advantages[idx]
                    seq = full_seqs[k_i]
                    p_len = p_lens[k_i]
                    new_lp = sequence_token_logprobs(policy, seq, p_len)
                    old_lp = old_lps[k_i]
                    ref_lp = ref_lps[k_i]

                    ratio = torch.exp(new_lp - old_lp)
                    clipped = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps)
                    pg_loss = -torch.minimum(ratio * adv, clipped * adv)

                    # Unbiased non-negative KL approximation: exp(ref - new) - (ref - new) - 1
                    log_r = torch.clamp(ref_lp - new_lp, -10.0, 10.0)
                    kl = torch.exp(log_r) - log_r - 1.0
                    seq_loss = (pg_loss + args.kl_beta * kl).mean() / n_act
                    seq_loss.backward()

                    ep_kl += float(kl.mean().item()) / n_act
                    ep_loss += float(seq_loss.item())

                torch.nn.utils.clip_grad_norm_(opt_params, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                total_kl = ep_kl
                total_loss_val = ep_loss
                if _ppo_ep + 1 < args.ppo_epochs and args.max_kl > 0 and ep_kl > args.max_kl:
                    print(
                        f"  [step {step:03d}] [kl-guard] ep_kl={ep_kl:.4f} > {args.max_kl:.2f}; skipping remaining PPO epochs",
                        flush=True,
                    )
                    break

            scheduler.step()

            if step % 5 == 0 or step == 1 or step == args.steps:
                print(
                    f"  [step {step:03d}/{args.steps}] rew={mean_rew:.3f} compile={comp_rate:.1%} "
                    f"pass={pass_rate:.1%} (ctx={ctx_pass:.1%} algo={alg_pass:.1%}) "
                    f"active={active_groups}/{args.prompts_per_step} "
                    f"kl={total_kl:.4f} loss={total_loss_val:.4f} ({(time.time() - t0) / 60:.1f}m)",
                    flush=True,
                )
            logs.append({
                "step": step,
                "rew": round(mean_rew, 4),
                "compile": round(comp_rate, 4),
                "pass": round(pass_rate, 4),
                "ctx_pass": round(ctx_pass, 4),
                "algo_pass": round(alg_pass, 4),
                "kl": round(total_kl, 4),
                "active": active_groups,
            })
            _save_state(step)

    # Merge LoRA (if used), save final merged bf16 GRPO checkpoint, and free optimizer/ref before eval.
    # The fp32 adapters are kept beside it (the bf16 merge can round away small updates).
    adapters = lora_adapter_state(policy) if args.lora else None
    if args.lora:
        n_merged = merge_lora_inplace(policy)
        print(f"Merged {n_merged} LoRA layers into bf16 base weights.", flush=True)

    def _build_ckpt(tmp: Path) -> None:
        policy.save_pretrained(tmp)
        tokenizer.save_pretrained(tmp)
        if adapters is not None:
            torch.save(adapters, tmp / "lora_adapters_fp32.pt")

    atomic_write_dir(args.out_ckpt, _build_ckpt)
    if ref_model is not None:
        del ref_model
    del optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()

    print(f"\nEvaluating GRPO checkpoint {args.out_ckpt} on SwiftEval-25 & HumanEval-Swift...", flush=True)
    rep = run_benchmark_eval(
        policy,
        tokenizer,
        tag=args.tag,
        model_id=f"{args.sft_ckpt}::GRPO({args.steps}steps)",
        thinking=args.thinking,
        runs_dir=Path("/content/grpo_runs"),
        results_dir=args.results_dir,
        workers=args.workers,
    )
    rep["grpo_logs"] = logs
    rep["grpo_elapsed_min"] = round((time.time() - t0) / 60, 2)
    if args.lora:
        rep["lora"] = {"r": args.lora_r, "alpha": args.lora_alpha}
    (args.results_dir / f"{args.tag}.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")

    if args.backup_dir:
        res_dst = args.backup_dir / "results"
        res_dst.mkdir(parents=True, exist_ok=True)
        for name in (f"{args.tag}.json", f"{args.tag}_summary.md"):
            p = args.results_dir / name
            if p.exists():
                shutil.copy2(p, res_dst / name)
        ckpt_dst = args.backup_dir / "checkpoints" / args.out_ckpt.name
        ok, msg = safe_mirror(args.out_ckpt, ckpt_dst)
        print(("" if ok else "[WARN] ") + msg + ("" if ok else f"; checkpoint kept at {args.out_ckpt}"), flush=True)

    print("PHASE3_GRPO_DONE", flush=True)


if __name__ == "__main__":
    main()
