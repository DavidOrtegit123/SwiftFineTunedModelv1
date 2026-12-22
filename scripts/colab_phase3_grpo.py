"""Phase 3: Compiler-in-the-Loop GRPO (RLVR) with Swift 6.4 Verification Rewards.

Trains a Swift SFT checkpoint using Group Relative Policy Optimization (GRPO) with live Swift 6.4 compilation and
unit-test execution rewards (`score_rollout`):
  - -0.25: the code redeclares a context symbol, or names a pass-marker prefix (`marker_in_code`); not compiled
  - -0.15: missing/empty code block
  - -0.05: compile error in an unfenced reply
  -  0.00: compile error in a fenced reply
  - +0.15: compiles but fails or skips the tests (`--compile-reward`)
  - +1.00: compiles and the tests print this rollout's secret pass marker once, on its own line

Training controls (all part of the resume fingerprint):
  - `--precision`: fp32 master weights under bf16 autocast, Kahan-compensated bf16 AdamW, or the v3 full-bf16 AdamW
    (scripts/bf16_optim.py). The frozen reference model stays bf16 (CPU-offloaded under `--offload-ref auto`).
  - `--kl-guard-mode old_policy` (default) skips a further PPO epoch's update when the policy has moved more than
    `--max-kl` from the rollout policy; `ref` is the v3 rule (cumulative KL to the frozen reference).
  - `--logprob-temp`: score tokens at temperature 1 (v3) or at the sampling temperature.
  - DAPO-style: `--loss-agg token`, `--clip-eps-high`, `--advantage-norm mean_only` (Dr. GRPO) and
    `--max-zero-var-retries` (replace zero-variance groups with fresh prompts from the same pool).

v3 reproduction: `--precision bf16_pure --kl-guard-mode ref` (the other new flags default to v3 behaviour).
Pure PyTorch + transformers (no trl/datasets conflicts), memory-safe on L4 (22 GB) and A100.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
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
from scripts.colab_phase1_data import assemble_unit_test_swift
from scripts.colab_phase2_sft import cuda_setup, load_base_model, render_chat, run_benchmark_eval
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

# Arguments that change the training trajectory; with the data hash and the resolved precision they form the resume
# fingerprint, so a saved state from a different configuration is refused.
RUN_FP_ARGS = ("thinking", "steps", "prompts_per_step", "group_size", "lr", "warmup_steps", "max_kl", "kl_beta",
               "clip_eps", "ppo_epochs", "compile_reward", "max_new_tokens", "temp", "lora", "lora_r", "lora_alpha",
               "context_ratio", "seed", "kl_guard_mode", "logprob_temp", "loss_agg", "clip_eps_high",
               "advantage_norm", "max_zero_var_retries")
ZERO_VAR_STD = 1e-5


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


def sequence_token_logprobs(model, full_ids, prompt_len: int, temperature: float = 1.0):
    """Return per-token log-probabilities for completion tokens [prompt_len:], from logits / temperature."""
    import torch
    import torch.nn.functional as F

    attn_mask = torch.ones_like(full_ids)
    logits = model(input_ids=full_ids, attention_mask=attn_mask).logits[:, prompt_len - 1 : -1, :].float()
    if temperature != 1.0:
        logits = logits / temperature
    target = full_ids[:, prompt_len:]
    log_probs = F.log_softmax(logits, dim=-1)
    token_lp = log_probs.gather(dim=-1, index=target.unsqueeze(-1)).squeeze(-1)
    return token_lp.squeeze(0)


def logprob_temperature(mode: str, sampling_temp: float) -> float:
    """`unit`: score at temperature 1 (v3). `sampling`: score at the rollout temperature (when it is > 0)."""
    if mode == "unit":
        return 1.0
    if mode == "sampling":
        return float(sampling_temp) if sampling_temp > 0 else 1.0
    raise ValueError(f"unknown --logprob-temp {mode!r}")


def group_is_zero_variance(rewards: list[float]) -> bool:
    mu = sum(rewards) / len(rewards)
    return math.sqrt(sum((x - mu) ** 2 for x in rewards) / len(rewards)) < ZERO_VAR_STD


def group_advantages(rewards: list[float], group_size: int, mode: str = "std") -> tuple[list[float], int]:
    """Group-relative advantages for consecutive groups of `group_size` rewards, and the count of active groups.

    `std`: (r - mean) / (std + 1e-6), clipped to [-3, 3] (v3). `mean_only`: r - mean (Dr. GRPO, no std division).
    Zero-variance groups get zero advantages either way.
    """
    if mode not in ("std", "mean_only"):
        raise ValueError(f"unknown --advantage-norm {mode!r}")
    advantages: list[float] = []
    active = 0
    for g0 in range(0, len(rewards), group_size):
        grp = rewards[g0 : g0 + group_size]
        mu = sum(grp) / len(grp)
        std = math.sqrt(sum((x - mu) ** 2 for x in grp) / len(grp))
        if std < ZERO_VAR_STD:
            advantages.extend([0.0] * len(grp))
            continue
        active += 1
        if mode == "std":
            advantages.extend([max(-3.0, min(3.0, (x - mu) / (std + 1e-6))) for x in grp])
        else:
            advantages.extend([x - mu for x in grp])
    return advantages, active


def refill_zero_variance_groups(groups: list[dict], *, max_retries: int, draw, rollout) -> dict:
    """DAPO dynamic sampling: replace zero-variance groups with fresh prompts from the same pool.

    `groups` are dicts with `pool` and `rewards`; each round, every still-zero-variance slot draws a new prompt with
    `draw(pool)` (so context/algorithm quotas are kept) and `rollout([(prob, pool), ...])` returns the new groups.
    A slot is replaced only by a group with reward variance. After `max_retries` rounds the remaining
    zero-variance groups stay (zero advantage) and are counted in `exhausted_retries`.
    """
    stats = {"replaced_groups": 0, "resampled_groups": 0, "exhausted_retries": 0}
    if max_retries <= 0:
        return stats
    for _ in range(max_retries):
        bad = [i for i, g in enumerate(groups) if group_is_zero_variance(g["rewards"])]
        if not bad:
            break
        fresh = rollout([(draw(groups[i]["pool"]), groups[i]["pool"]) for i in bad])
        stats["resampled_groups"] += len(bad)
        for i, g in zip(bad, fresh):
            if g["pool"] != groups[i]["pool"]:
                raise RuntimeError("replacement group came from a different pool")
            if not group_is_zero_variance(g["rewards"]):
                groups[i] = g
                stats["replaced_groups"] += 1
    stats["exhausted_retries"] = sum(1 for g in groups if group_is_zero_variance(g["rewards"]))
    return stats


class SpareGroups:
    """Spare prompts generated in the same batch as a step's scheduled ones, so replacing a zero-variance group needs
    no second generation pass. Spares are drawn right after the scheduled prompts and `put_back` returns the unused
    ones, so the prompt order is the same as drawing replacements only when needed."""

    def __init__(self, groups: list[dict], score):
        self.groups, self.score, self.taken = list(groups), score, []

    def draw(self, pool: str) -> dict:
        i = next(i for i, g in enumerate(self.groups) if g["pool"] == pool)
        self.taken.append(self.groups.pop(i))
        return self.taken[-1]["prob"]

    def rollout(self, slots: list[tuple[dict, str]]) -> list[dict]:
        taken, self.taken = self.taken, []
        if [(g["prob"], g["pool"]) for g in taken] != list(slots):
            raise RuntimeError("spare groups do not match the requested prompts")
        return self.score(taken)

    def put_back(self, queues: dict[str, list]) -> None:
        for g in reversed(self.groups):
            queues[g["pool"]].append(g["prob"])
        self.groups = []


class FinishedRows:
    """A generate() stopping criterion that never stops anything: it reports each row once, soon after its end token,
    so its answer can be compiled while the longer rows are still generating. Checks every `every` tokens."""

    def __init__(self, prompt_len: int, eos_token_id: int, on_done, every: int = 16):
        self.prompt_len, self.eos, self.on_done, self.every = prompt_len, eos_token_id, on_done, every
        self.calls, self.done = 0, set()

    def __call__(self, input_ids, scores, **kwargs):
        import torch

        self.calls += 1
        if self.calls % self.every == 0:
            made = input_ids[:, self.prompt_len :]
            for i in torch.nonzero((made == self.eos).any(dim=1)).flatten().tolist():
                if i not in self.done:
                    self.done.add(i)
                    ids = made[i].tolist()
                    self.on_done(i, ids[: ids.index(self.eos) + 1])
        return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)


def grpo_token_terms(new_lp, old_lp, ref_lp, adv: float, *, clip_low: float, clip_high: float, kl_beta: float):
    """Per-token GRPO loss (clipped policy gradient + kl_beta * KL to the reference) and, detached, the per-token KL
    estimates to the reference and to the rollout (old) policy. Ratios are clipped to [1 - clip_low, 1 + clip_high].

    KL uses the non-negative estimator exp(d) - d - 1 with d = other - new, clamped to [-10, 10].
    """
    import torch

    ratio = torch.exp(new_lp - old_lp)
    clipped = torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high)
    pg_loss = -torch.minimum(ratio * adv, clipped * adv)
    log_r = torch.clamp(ref_lp - new_lp, -10.0, 10.0)
    kl = torch.exp(log_r) - log_r - 1.0
    with torch.no_grad():
        log_o = torch.clamp(old_lp - new_lp, -10.0, 10.0)
        step_kl = torch.exp(log_o) - log_o - 1.0
    return pg_loss + kl_beta * kl, kl.detach(), step_kl


def reduce_sequence_loss(per_token, *, loss_agg: str, n_act: int, total_tokens: int):
    """This sequence's share of the step loss. `sequence`: mean over its tokens, averaged over sequences (v3).
    `token`: sum over its tokens divided by all active completion tokens in the step (exact token mean)."""
    if loss_agg == "sequence":
        return per_token.mean() / n_act
    if loss_agg == "token":
        return per_token.sum() / total_tokens
    raise ValueError(f"unknown --loss-agg {loss_agg!r}")


def ppo_update(policy, optimizer, params, *, seqs, p_lens, old_lps, ref_lps, advs, ppo_epochs: int, clip_eps: float,
               clip_eps_high: float | None, kl_beta: float, max_kl: float, kl_guard_mode: str, loss_agg: str,
               logprob_fn, autocast=contextlib.nullcontext, max_grad_norm: float = 1.0, log=None) -> dict:
    """Multi-epoch PPO-clip update on the active rollouts of one GRPO step.

    KL guard (`max_kl > 0`):
      - `ref` (v3): after an epoch's update, skip the remaining epochs if that epoch's mean KL to the frozen
        reference exceeded `max_kl`.
      - `old_policy`: each later epoch measures the mean KL between the current policy and the rollout (old)
        policy in its own forward pass; above `max_kl` (or NaN) its gradients are discarded, no update is made and
        the remaining epochs are skipped. Drift from the reference accumulated over earlier steps does not count.

    Returns `ppo_epochs_run` (updates applied), `kl` (reference KL of the last applied epoch), `step_kl` (the last
    measured KL to the rollout policy; 0 when only the first epoch ran, which is the rollout policy itself),
    `loss` and `kl_guard` (the rule that stopped early, if any).
    """
    import torch

    if kl_guard_mode not in ("old_policy", "ref"):
        raise ValueError(f"unknown --kl-guard-mode {kl_guard_mode!r}")
    log = log or (lambda msg: print(msg, flush=True))
    n_act = len(seqs)
    total_tokens = sum(int(lp.numel()) for lp in old_lps)
    clip_high = clip_eps if clip_eps_high is None else clip_eps_high
    n_epochs = max(1, ppo_epochs)
    out = {"ppo_epochs_run": 0, "kl": 0.0, "step_kl": 0.0, "loss": 0.0, "kl_guard": None}
    for ep in range(n_epochs):
        optimizer.zero_grad(set_to_none=True)
        ep_kl = ep_step_kl = ep_loss = 0.0
        for k in range(n_act):
            with autocast():
                new_lp = logprob_fn(policy, seqs[k], p_lens[k])
            per_tok, kl_tok, step_kl_tok = grpo_token_terms(new_lp, old_lps[k], ref_lps[k], advs[k],
                                                            clip_low=clip_eps, clip_high=clip_high, kl_beta=kl_beta)
            seq_loss = reduce_sequence_loss(per_tok, loss_agg=loss_agg, n_act=n_act, total_tokens=total_tokens)
            seq_loss.backward()
            ep_kl += float(kl_tok.mean().item()) / n_act
            ep_step_kl += float(step_kl_tok.mean().item()) / n_act
            ep_loss += float(seq_loss.item())
        if ep > 0:
            out["step_kl"] = ep_step_kl
        if kl_guard_mode == "old_policy" and ep > 0 and max_kl > 0 and not ep_step_kl <= max_kl:
            optimizer.zero_grad(set_to_none=True)
            out["kl_guard"] = "old_policy"
            log(f"  [kl-guard] step_kl={ep_step_kl:.4f} > {max_kl:.4f} before PPO epoch {ep + 1}; "
                "update discarded, skipping remaining PPO epochs")
            break
        torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        out.update(ppo_epochs_run=ep + 1, kl=ep_kl, loss=ep_loss)
        if kl_guard_mode == "ref" and ep + 1 < ppo_epochs and max_kl > 0 and ep_kl > max_kl:
            out["kl_guard"] = "ref"
            log(f"  [kl-guard] ep_kl={ep_kl:.4f} > {max_kl:.2f}; skipping remaining PPO epochs")
            break
    return out


def generation_chunk(n_params_b: float, vram_gb: float) -> int:
    """Answers generated per batch in full fine-tuning (speed and memory only). A 0.5B model on a 40 GB GPU takes a
    whole 5 x 8 step and its spare prompts at once, which costs little more time than one small batch."""
    big = vram_gb >= 35
    if n_params_b >= 2.5:
        return 10 if big else 5
    if n_params_b >= 1.2:
        return 20 if big else 8
    return 80 if big else 16


def needs_grad_checkpointing(n_params_b: float, vram_gb: float) -> bool:
    """Checkpointing trades speed for memory. The update runs one sequence at a time, so 0.5B on 40 GB can skip it."""
    return vram_gb < 35 or n_params_b >= 1.2


def evaluate_or_skip(*, skip: bool, tag: str, model_id: str, results_dir: Path, run_eval) -> dict:
    """The public benchmark report, or with --skip-public-eval a report and summary that say none was produced."""
    if not skip:
        return run_eval()
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / f"{tag}_summary.md").write_text(
        f"# {tag}\n\nPublic benchmark evaluation skipped (--skip-public-eval). "
        "No SwiftEval or HumanEval-Swift scores were produced for this run.\n", encoding="utf-8")
    print("Public evaluation skipped", flush=True)
    return {"tag": tag, "model_id": model_id,
            "evaluation": {"public_benchmarks": "skipped", "reason": "--skip-public-eval"}}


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
    ap.add_argument("--max-kl", type=float, default=0.15, help="KL threshold for --kl-guard-mode (<=0 disables).")
    ap.add_argument("--kl-guard-mode", choices=["old_policy", "ref"], default="old_policy",
                    help="old_policy: skip a further PPO epoch's update when KL(current || rollout policy) > --max-kl. "
                         "ref: the v3 rule, skip further epochs when KL to the frozen reference > --max-kl.")
    ap.add_argument("--kl-beta", type=float, default=0.015)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--clip-eps-high", type=float, default=None,
                    help="Upper ratio clip (DAPO clip-higher, e.g. 0.28); default: --clip-eps (symmetric, v3).")
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--loss-agg", choices=["sequence", "token"], default="sequence",
                    help="sequence: mean per sequence, then over sequences (v3). token: mean over all active "
                         "completion tokens in the step (DAPO).")
    ap.add_argument("--advantage-norm", choices=["std", "mean_only"], default="std",
                    help="std: (r - mean) / std (v3). mean_only: r - mean (Dr. GRPO).")
    ap.add_argument("--max-zero-var-retries", type=int, default=0,
                    help="Resampling rounds per step that replace zero-variance groups with fresh prompts from the "
                         "same pool (DAPO dynamic sampling); 0 disables (v3).")
    ap.add_argument("--logprob-temp", choices=["unit", "sampling"], default="unit",
                    help="unit: score log-probs at temperature 1 (v3). sampling: at --temp, matching the rollouts.")
    ap.add_argument("--compile-reward", type=float, default=0.15)
    ap.add_argument("--max-new-tokens", type=int, default=768)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--lora", action="store_true", help="Train LoRA adapters on top of frozen SFT base (disable_lora gives exact ref_model at zero extra VRAM).")
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lora-alpha", type=float, default=128.0)
    ap.add_argument("--precision", choices=PRECISION_CHOICES, default="auto",
                    help="auto: fp32_master_bf16 when its static footprint fits the GPU, else bf16_kahan. "
                         "bf16_pure: the v3 full-bf16 AdamW (discards most small updates); use only to reproduce v3. "
                         "LoRA always trains fp32 adapters on a bf16 base (auto/bf16_pure).")
    ap.add_argument("--save-fp32-weights", choices=["auto", "always", "never"], default="auto",
                    help=f"Also save fp32 master weights as {FP32_WEIGHTS_FILE} in the checkpoint (for fp32 soups). "
                         "auto: with fp32_master_bf16; always: also bf16_kahan.")
    ap.add_argument("--workers", type=int, default=min(12, max(2, os.cpu_count() or 4)))
    ap.add_argument("--context-ratio", type=float, default=0.40, help="Target fraction of context-given RL tasks per step when both pools exist.")
    ap.add_argument("--offload-ref", choices=["auto", "always", "never"], default="auto", help="Keep frozen ref_model on CPU except during ref logprob forward pass (saves 3-6 GB VRAM for 1.5B/3B).")
    ap.add_argument("--backup-dir", type=Path, default=None, help="Optional Google Drive directory to mirror checkpoint and results.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--state-dir", type=Path, default=None, help="Resumable training state (default: <out-ckpt>_state).")
    ap.add_argument("--save-every", type=int, default=10, help="Save resumable state every N steps and at the last step (0 disables).")
    ap.add_argument("--resume", choices=["auto", "never", "require"], default="auto",
                    help="auto: resume from a matching saved state if present; never: start over; require: fail without one.")
    ap.add_argument("--skip-public-eval", action="store_true",
                    help="Skip all public benchmark calls; keep and back up the checkpoint and training logs.")
    args = ap.parse_args()
    if args.max_zero_var_retries < 0:
        raise SystemExit("--max-zero-var-retries must be >= 0")
    state_dir = args.state_dir or args.out_ckpt.with_name(f"{args.out_ckpt.name}_state")

    import torch
    from transformers import AutoTokenizer

    device, bf16_ok, vram_gb = cuda_setup()
    swiftly_bin = Path.home() / ".local/share/swiftly/bin"
    if (swiftly_bin / "swift").exists() and str(swiftly_bin) not in os.environ.get("PATH", ""):
        os.environ["PATH"] = f"{swiftly_bin}:{os.environ['PATH']}"
    print("Swift toolchain:", swift_version(backend="colab"), flush=True)

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    rng = random.Random(args.seed)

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
    stratified = bool(ctx_pool and algo_pool and 0.0 < args.context_ratio < 1.0)

    def _draw(pool_name: str) -> dict:
        if pool_name == "ctx":
            return _next_from(ctx_pool, ctx_q)
        if pool_name == "algo":
            return _next_from(algo_pool, algo_q)
        return _next_from(rl_problems, all_q)

    tokenizer = AutoTokenizer.from_pretrained(str(args.sft_ckpt), trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    policy = load_base_model(str(args.sft_ckpt), load_dtype_for(args.precision, lora=args.lora, low_dtype=dtype))
    n_params = sum(p.numel() for p in policy.parameters())
    n_params_b = n_params / 1e9
    try:
        precision = resolve_precision(args.precision, lora=args.lora, n_params=n_params, vram_gb=vram_gb,
                                      bf16_ok=bf16_ok)
    except ValueError as e:
        raise SystemExit(str(e))
    cast_parameters_(policy, train_dtype(precision, dtype))
    policy = policy.to(device)
    amp = autocast_factory(precision, device)
    save_fp32 = want_fp32_weights(args.save_fp32_weights, precision)
    lp_temp = logprob_temperature(args.logprob_temp, args.temp)
    logprob_fn = lambda m, seq, p_len: sequence_token_logprobs(m, seq, p_len, temperature=lp_temp)  # noqa: E731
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
        gen_chunk = generation_chunk(n_params_b, vram_gb)

        ref_model = load_base_model(str(args.sft_ckpt), dtype)  # frozen reference stays bf16 in every precision
        if not offload_ref:
            ref_model = ref_model.to(device)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)
        print(
            f"Policy: {n_params_b:.2f}B params | precision={precision} "
            f"(static ~{static_footprint_gb(precision, n_params):.1f} GB) | VRAM={vram_gb:.1f} GB | "
            f"gen_chunk={gen_chunk} | offload_ref={offload_ref} | fp32 weights saved: {save_fp32}",
            flush=True,
        )
    print(
        f"GRPO controls: kl_guard={args.kl_guard_mode} (max_kl={args.max_kl}) | logprob_temp={lp_temp:g} | "
        f"loss_agg={args.loss_agg} | clip=[{1 - args.clip_eps:g}, "
        f"{1 + (args.clip_eps if args.clip_eps_high is None else args.clip_eps_high):g}] | "
        f"advantage_norm={args.advantage_norm} | max_zero_var_retries={args.max_zero_var_retries}",
        flush=True,
    )

    opt_params = trainable_parameters(policy)
    optimizer = make_optimizer(precision, opt_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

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
        "precision": precision,
        **{k: getattr(args, k) for k in RUN_FP_ARGS},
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

    # Most answers compile in 1-4 s, a few valid ones in about 25 s. Past 30 s (60 s until Round 5) it counts as an error.
    with LocalCompilePool(workers=args.workers, compile_timeout_s=30) as pool, \
            ThreadPoolExecutor(max_workers=args.workers) as scorer:

        def _submit(prob: dict, comp_ids: list[int]):
            text = tokenizer.decode(comp_ids, skip_special_tokens=True)
            return scorer.submit(score_rollout, pool, prob, text, compile_reward=args.compile_reward)

        def _generate_groups(slots: list[tuple[dict, str]]) -> list[dict]:
            """Generate `group_size` completions per (problem, pool) slot, starting to score each one as it ends."""
            nonlocal gen_chunk
            probs = [p for p, _ in slots]
            rendered_prompts = [
                render_chat(
                    tokenizer,
                    [{"role": "system", "content": p["system"]}, {"role": "user", "content": p["user"]}],
                    add_generation_prompt=True,
                    thinking=args.thinking,
                )
                for p in probs
            ]
            expanded_prompts = [rp for rp in rendered_prompts for _ in range(args.group_size)]

            # Generate in VRAM-safe chunks with automatic OOM halving
            prompt_ids: list[list[int]] = []
            comp_ids: list[list[int]] = []
            futures: list = []
            expanded_probs = [p for p in probs for _ in range(args.group_size)]
            gs = 0
            while gs < len(expanded_prompts):
                sub_p = expanded_prompts[gs : gs + gen_chunk]
                try:
                    enc = tokenizer(sub_p, return_tensors="pt", padding=True).to(device)
                    in_len = enc["input_ids"].shape[1]
                    early: dict[int, object] = {}

                    def _on_done(i: int, ids: list[int], base=gs, early=early) -> None:
                        early[i] = _submit(expanded_probs[base + i], ids)

                    with torch.no_grad(), amp():
                        out_ids = policy.generate(
                            **enc,
                            max_new_tokens=args.max_new_tokens,
                            do_sample=True,
                            temperature=args.temp,
                            top_p=0.95,
                            pad_token_id=tokenizer.pad_token_id,
                            eos_token_id=tokenizer.eos_token_id,
                            stopping_criteria=[FinishedRows(in_len, tokenizer.eos_token_id, _on_done)],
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
                    c_ids = []
                    for tok in raw_comp:
                        c_ids.append(int(tok))
                        if tok == tokenizer.eos_token_id:
                            break
                    if not c_ids:
                        c_ids = [tokenizer.eos_token_id]
                    prompt_ids.append(p_ids)
                    comp_ids.append(c_ids)
                    futures.append(early[i] if i in early else _submit(expanded_probs[gs + i], c_ids))
                gs += len(sub_p)

            G = args.group_size
            return [
                {"prob": prob, "pool": pool_name, "prompt_ids": prompt_ids[j * G : (j + 1) * G],
                 "comp_ids": comp_ids[j * G : (j + 1) * G], "futures": futures[j * G : (j + 1) * G]}
                for j, (prob, pool_name) in enumerate(slots)
            ]

        def _score_groups(groups: list[dict]) -> list[dict]:
            """Wait for the Swift compiler and unit tests, then add rewards and statuses."""
            out = []
            for g in groups:
                scored = [f.result() for f in g.pop("futures")]
                out.append({**g, "rewards": [s[0] for s in scored], "statuses": [s[1] for s in scored]})
            return out

        def _rollout_groups(slots: list[tuple[dict, str]]) -> list[dict]:
            return _score_groups(_generate_groups(slots))

        for step in range(start_step + 1, args.steps + 1):
            if stratified:
                n_ctx = max(1, min(args.prompts_per_step - 1, round(args.prompts_per_step * args.context_ratio)))
                n_algo = args.prompts_per_step - n_ctx
                slots = [(_draw("ctx"), "ctx") for _ in range(n_ctx)] + [(_draw("algo"), "algo") for _ in range(n_algo)]
                rng.shuffle(slots)
            else:
                slots = [(_draw("all"), "all") for _ in range(args.prompts_per_step)]

            # 1. Rollout G completions per prompt and score them (Swift 6.4 compiler + unit tests)
            policy.eval()
            if hasattr(policy, "gradient_checkpointing_disable"):
                policy.gradient_checkpointing_disable()
            if hasattr(policy.config, "use_cache"):
                policy.config.use_cache = True
            tokenizer.padding_side = "left"
            spares = None
            if args.max_zero_var_retries == 1 and gen_chunk >= 2 * len(slots) * args.group_size:
                made = _generate_groups(slots + [(_draw(pool_name), pool_name) for _, pool_name in slots])
                spares = SpareGroups(made[len(slots):], _score_groups)
                groups = _score_groups(made[: len(slots)])
            else:
                groups = _rollout_groups(slots)

            # Step metrics describe the scheduled prompts (before any zero-variance replacement), as in v3.
            statuses = [st for g in groups for st in g["statuses"]]
            rewards0 = [r for g in groups for r in g["rewards"]]
            pass_rate = sum(1 for st in statuses if st == "pass") / len(statuses)
            comp_rate = sum(1 for st in statuses if st in ("pass", "compiled_only")) / len(statuses)
            mean_rew = sum(rewards0) / len(rewards0)
            ctx_flags = [bool(g["prob"].get("context", "").strip()) for g in groups for _ in g["statuses"]]
            n_ctx_r = sum(ctx_flags)
            n_alg_r = len(ctx_flags) - n_ctx_r
            ctx_pass = sum(1 for st, cf in zip(statuses, ctx_flags) if cf and st == "pass") / max(1, n_ctx_r)
            alg_pass = sum(1 for st, cf in zip(statuses, ctx_flags) if (not cf) and st == "pass") / max(1, n_alg_r)

            # 2. DAPO dynamic sampling: replace zero-variance groups with fresh prompts from the same pool
            refill = refill_zero_variance_groups(groups, max_retries=args.max_zero_var_retries,
                                                 draw=spares.draw if spares else _draw,
                                                 rollout=spares.rollout if spares else _rollout_groups)
            if spares:
                spares.put_back({"ctx": ctx_q, "algo": algo_q, "all": all_q})

            # 3. Compute group-relative advantages
            rewards = [r for g in groups for r in g["rewards"]]
            rollout_prompt_ids = [ids for g in groups for ids in g["prompt_ids"]]
            rollout_comp_ids = [ids for g in groups for ids in g["comp_ids"]]
            advantages, active_groups = group_advantages(rewards, args.group_size, args.advantage_norm)

            base_log = {"step": step, "rew": round(mean_rew, 4), "compile": round(comp_rate, 4),
                        "pass": round(pass_rate, 4)}
            dapo_log = {**refill} if args.max_zero_var_retries > 0 else {}
            active_indices = [i for i, a in enumerate(advantages) if abs(a) > 1e-6 and len(rollout_comp_ids[i]) > 1]
            if not active_indices:
                scheduler.step()
                print(
                    f"  [step {step:03d}/{args.steps}] SKIP (0 active groups) | "
                    f"rew={mean_rew:.3f} compile={comp_rate:.1%} pass={pass_rate:.1%} ({(time.time() - t0) / 60:.1f}m)",
                    flush=True,
                )
                logs.append({**base_log, "active": 0, "ppo_epochs_run": 0, "step_kl": 0.0, **dapo_log})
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
                    with amp():
                        old_lps.append(logprob_fn(policy, seq, len(p_ids)).detach())

                if args.lora:
                    with disable_lora(policy):
                        for seq, p_len in zip(full_seqs, p_lens):
                            ref_lps.append(logprob_fn(policy, seq, p_len).detach())
                else:
                    if offload_ref:
                        ref_model.to(device)
                    for seq, p_len in zip(full_seqs, p_lens):
                        with amp():
                            ref_lps.append(logprob_fn(ref_model, seq, p_len).detach())
                    if offload_ref:
                        ref_model.to("cpu")
                        torch.cuda.empty_cache()

            # 5. GRPO policy update (multi-epoch PPO clip with gradient checkpointing)
            policy.train()
            if hasattr(policy.config, "use_cache"):
                policy.config.use_cache = False
            if needs_grad_checkpointing(n_params_b, vram_gb):
                enable_grad_checkpointing(policy)

            upd = ppo_update(
                policy, optimizer, opt_params,
                seqs=full_seqs, p_lens=p_lens, old_lps=old_lps, ref_lps=ref_lps,
                advs=[advantages[i] for i in active_indices],
                ppo_epochs=args.ppo_epochs, clip_eps=args.clip_eps, clip_eps_high=args.clip_eps_high,
                kl_beta=args.kl_beta, max_kl=args.max_kl, kl_guard_mode=args.kl_guard_mode, loss_agg=args.loss_agg,
                logprob_fn=logprob_fn, autocast=amp,
                log=lambda msg, s=step: print(f"  [step {s:03d}]{msg[1:]}", flush=True),
            )
            total_kl, total_loss_val = upd["kl"], upd["loss"]

            scheduler.step()

            if step % 5 == 0 or step == 1 or step == args.steps:
                print(
                    f"  [step {step:03d}/{args.steps}] rew={mean_rew:.3f} compile={comp_rate:.1%} "
                    f"pass={pass_rate:.1%} (ctx={ctx_pass:.1%} algo={alg_pass:.1%}) "
                    f"active={active_groups}/{args.prompts_per_step} "
                    f"kl={total_kl:.4f} step_kl={upd['step_kl']:.4f} epochs={upd['ppo_epochs_run']} "
                    f"loss={total_loss_val:.4f} ({(time.time() - t0) / 60:.1f}m)",
                    flush=True,
                )
            logs.append({
                **base_log,
                "ctx_pass": round(ctx_pass, 4),
                "algo_pass": round(alg_pass, 4),
                "kl": round(total_kl, 4),
                "active": active_groups,
                "ppo_epochs_run": upd["ppo_epochs_run"],
                "step_kl": round(upd["step_kl"], 6),
                **dapo_log,
            })
            _save_state(step)

    # Save the final bf16 GRPO checkpoint (LoRA merged), plus fp32 weights when requested, then free the
    # optimizer and reference before eval. LoRA keeps its fp32 adapters beside it (the bf16 merge can round away
    # small updates).
    adapters = lora_adapter_state(policy) if args.lora else None
    master = fp32_master_state(policy, optimizer) if save_fp32 else None
    if args.lora:
        n_merged = merge_lora_inplace(policy)
        print(f"Merged {n_merged} LoRA layers into bf16 base weights.", flush=True)

    def _build_ckpt(tmp: Path) -> None:
        save_bf16_pretrained(policy, tmp, dtype)  # deployment weights stay bf16 whatever the precision
        tokenizer.save_pretrained(tmp)
        if adapters is not None:
            torch.save(adapters, tmp / "lora_adapters_fp32.pt")
        if master is not None:
            save_fp32_weights(master, tmp / FP32_WEIGHTS_FILE, precision=precision)

    atomic_write_dir(args.out_ckpt, _build_ckpt)
    del master
    if ref_model is not None:
        del ref_model
    del optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()
    if precision != "bf16_pure" and not args.skip_public_eval:
        # Evaluate exactly the saved bf16 checkpoint, not the fp32 (or Kahan) training weights.
        del policy, opt_params
        gc.collect()
        torch.cuda.empty_cache()
        policy = load_base_model(str(args.out_ckpt), dtype).to(device)

    model_id = f"{args.sft_ckpt}::GRPO({args.steps}steps)"

    def _run_eval() -> dict:
        print(f"\nEvaluating GRPO checkpoint {args.out_ckpt} on SwiftEval-25 & HumanEval-Swift...", flush=True)
        return run_benchmark_eval(
            policy,
            tokenizer,
            tag=args.tag,
            model_id=model_id,
            thinking=args.thinking,
            runs_dir=Path("/content/grpo_runs"),
            results_dir=args.results_dir,
            workers=args.workers,
        )

    rep = evaluate_or_skip(skip=args.skip_public_eval, tag=args.tag, model_id=model_id,
                           results_dir=args.results_dir, run_eval=_run_eval)
    rep["grpo_logs"] = logs
    rep["grpo_elapsed_min"] = round((time.time() - t0) / 60, 2)
    rep["precision"] = precision
    rep["grpo_controls"] = {k: getattr(args, k) for k in ("kl_guard_mode", "max_kl", "logprob_temp", "loss_agg",
                                                          "clip_eps", "clip_eps_high", "advantage_norm",
                                                          "max_zero_var_retries")}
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
