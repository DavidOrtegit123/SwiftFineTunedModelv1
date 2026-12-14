"""Offline synthetic measurement of bf16 rounding in LoRA merges, soups and full-bf16 AdamW updates.

Training-script review item 5. CPU only, seeded, no model download, no GPU, no training run.

Part A: `LoRALinear.merged_weight` adds an fp32 delta to a bf16 base and casts back to bf16. How much of the
        delta survives, element-wise and in layer outputs (outputs computed in fp64 to isolate weight rounding)?
Part B: the soup `(1 - a) * SFT + a * GRPO`, computed in fp32 and cast to bf16, on bf16 checkpoints.
Part C: full fine-tuning (the 0.5B and 1.5B runs) keeps parameters and AdamW states in bf16 with no fp32 master
        copy. How much of each update is rounded away compared with an fp32-master run on identical gradients?

Weights are Gaussian with Qwen2.5-0.5B projection shapes. Real trained weights have heavier tails, and their
updates are not Gaussian. The numbers bound the effect for these assumptions. They are not measurements of the
released models.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.lora_utils import LoRALinear  # noqa: E402

SEED = 1234
# Qwen2.5-0.5B: hidden 896, 14 query heads and 2 KV heads of 64, intermediate 4864.
SHAPES = {"q_proj": (896, 896), "k_proj": (128, 896), "up_proj": (4864, 896), "down_proj": (896, 4864)}
BASE_STDS = (0.01, 0.02, 0.05)
DELTA_RATIOS = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2)  # rms(delta) / rms(base)
SOUP_ALPHAS = (0.20, 0.35, 0.50)
ADAM_LRS = (5e-6, 1e-5, 1.5e-5, 2e-5)  # GRPO v1, GRPO v2/v3, 1.5B SFT, SFT default
ADAM_STEPS = 100
ADAM_SNRS = (0.1, 1.0)  # gradient mean / per-step gradient noise
MAG_BUCKETS = (0.0, 2 ** -10, 2 ** -8, 2 ** -6, 2 ** -4, math.inf)


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def merge_stats(base_bf16: torch.Tensor, delta: torch.Tensor, merged_bf16: torch.Tensor, n_inputs: int = 256,
                seed: int = SEED, subspace: torch.Tensor | None = None) -> dict:
    """Compare the realised merge delta with the intended fp32 delta.

    Output errors use random Gaussian inputs and, when `subspace` (LoRA A) is given, inputs drawn from the row
    space of A, where the adapter's own signal is strongest. Both are computed in fp64.
    """
    w = base_bf16.double()
    d = delta.double()
    realised = merged_bf16.double() - w
    nz = d != 0
    lost = nz & (realised == 0)
    err = realised - d
    x = torch.randn(n_inputs, w.shape[1], generator=_gen(seed), dtype=torch.float64)
    y_delta = x @ d.T
    y_err = x @ err.T
    extra = {}
    if subspace is not None:
        xs = torch.randn(n_inputs, subspace.shape[0], generator=_gen(seed + 1), dtype=torch.float64) @ subspace.double()
        extra["output_rel_err_lora_subspace"] = round(((xs @ err.T).norm() / (xs @ d.T).norm()).item(), 4)
    return {
        "elements": int(d.numel()),
        "frac_delta_lost": round(lost.sum().item() / max(1, nz.sum().item()), 4),
        "delta_rel_err": round((err.norm() / d.norm()).item(), 4),
        "delta_cosine": round(torch.nn.functional.cosine_similarity(realised.flatten(), d.flatten(), dim=0).item(), 4),
        "realised_norm_ratio": round((realised.norm() / d.norm()).item(), 4),
        "output_rel_err": round((y_err.norm() / y_delta.norm()).item(), 4),
        **extra,
    }


def lora_with_delta(shape: tuple[int, int], base_std: float, ratio: float, seed: int, r: int = 64,
                    alpha: float = 128.0) -> tuple[LoRALinear, torch.Tensor]:
    """A LoRALinear on a bf16 base whose B is scaled so that rms(delta) = ratio * rms(base)."""
    out_f, in_f = shape
    g = _gen(seed)
    lin = torch.nn.Linear(in_f, out_f, bias=False)
    with torch.no_grad():
        lin.weight.copy_(torch.randn(out_f, in_f, generator=g) * base_std)
    lin = lin.to(torch.bfloat16)
    torch.manual_seed(seed)
    mod = LoRALinear(lin, r=r, alpha=alpha)
    with torch.no_grad():
        mod.lora_B.copy_(torch.randn(out_f, r, generator=g))
        delta = (mod.lora_B @ mod.lora_A) * mod.scaling
        target = ratio * lin.weight.float().pow(2).mean().sqrt()
        mod.lora_B.mul_(target / delta.pow(2).mean().sqrt())
        delta = (mod.lora_B.float() @ mod.lora_A.float()) * mod.scaling
    return mod, delta


def part_a(shapes=SHAPES, stds=BASE_STDS, ratios=DELTA_RATIOS) -> list[dict]:
    rows = []
    for i, (name, shape) in enumerate(shapes.items()):
        for j, std in enumerate(stds):
            for k, ratio in enumerate(ratios):
                mod, delta = lora_with_delta(shape, std, ratio, SEED + 1000 * i + 100 * j + k)
                merged = mod.merged_weight()
                assert merged.dtype == torch.bfloat16
                rows.append({"layer": name, "base_std": std, "delta_ratio": ratio,
                             **merge_stats(mod.base.weight.detach(), delta, merged, subspace=mod.lora_A.detach())})
    return rows


def part_b(stds=BASE_STDS, ratios=DELTA_RATIOS, alphas=SOUP_ALPHAS, shape=SHAPES["q_proj"]) -> list[dict]:
    rows = []
    for j, std in enumerate(stds):
        for k, ratio in enumerate(ratios):
            g = _gen(SEED + 7 + 10 * j + k)
            sft = (torch.randn(shape, generator=g) * std).to(torch.bfloat16)
            move = torch.randn(shape, generator=g) * (ratio * sft.float().pow(2).mean().sqrt())
            grpo = (sft.float() + move).to(torch.bfloat16)
            for a in alphas:
                soup = ((1.0 - a) * sft.float() + a * grpo.float()).to(torch.bfloat16)
                intended = a * (grpo.float() - sft.float())
                rows.append({"base_std": std, "grpo_move_ratio": ratio, "alpha": a,
                             **merge_stats(sft, intended, soup)})
    return rows


def adam_pair(shape: tuple[int, int], base_std: float, lr: float, snr: float, steps: int, seed: int) -> dict:
    """Run AdamW on a bf16 parameter (training code path) and on an fp32 copy with identical gradients."""
    g = _gen(seed)
    w0 = (torch.randn(shape, generator=g) * base_std).to(torch.bfloat16)
    p16 = torch.nn.Parameter(w0.clone())
    p32 = torch.nn.Parameter(w0.float().clone())
    kw = dict(lr=lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    o16, o32 = torch.optim.AdamW([p16], **kw), torch.optim.AdamW([p32], **kw)
    mu = torch.randn(shape, generator=g) * snr
    ever_changed = torch.zeros(shape, dtype=torch.bool)
    for _ in range(steps):
        grad = mu + torch.randn(shape, generator=g)
        p16.grad, p32.grad = grad.to(torch.bfloat16), grad.clone()
        prev = p16.detach().clone()
        o16.step()
        o32.step()
        ever_changed |= p16.detach() != prev
    u16 = p16.detach().double() - w0.double()
    u32 = p32.detach().double() - w0.double()
    mag = w0.abs().double()
    buckets = []
    for lo, hi in zip(MAG_BUCKETS[:-1], MAG_BUCKETS[1:]):
        m = (mag >= lo) & (mag < hi)
        if m.any():
            buckets.append({"abs_w_range": [lo, None if math.isinf(hi) else hi],
                            "share": round(m.float().mean().item(), 4),
                            "frac_ever_changed": round(ever_changed[m].float().mean().item(), 4),
                            "realised_norm_ratio": round((u16[m].norm() / u32[m].norm()).item(), 4)})
    return {
        "lr": lr, "snr": snr, "steps": steps, "base_std": base_std,
        "frac_ever_changed": round(ever_changed.float().mean().item(), 4),
        "realised_norm_ratio": round((u16.norm() / u32.norm()).item(), 4),
        "update_cosine": round(torch.nn.functional.cosine_similarity(u16.flatten(), u32.flatten(), dim=0).item(), 4),
        "fp32_update_rms": float(f"{u32.pow(2).mean().sqrt().item():.3e}"),
        "by_abs_weight": buckets,
    }


def part_c(lrs=ADAM_LRS, snrs=ADAM_SNRS, stds=(0.02,), steps=ADAM_STEPS, shape=(896, 896)) -> list[dict]:
    rows = []
    for i, lr in enumerate(lrs):
        for j, snr in enumerate(snrs):
            for k, std in enumerate(stds):
                rows.append(adam_pair(shape, std, lr, snr, steps, SEED + 100 * i + 10 * j + k))
    # RMSNorm weights sit near 1.0, where the bf16 spacing is 2^-7.
    rows.append({**adam_pair((1, 896), 0.0, 2e-5, 1.0, steps, SEED + 999), "note": "w0 = 0 control"})
    norm_like = adam_pair_norm(2e-5, steps)
    rows.append(norm_like)
    return rows


def adam_pair_norm(lr: float, steps: int) -> dict:
    p16 = torch.nn.Parameter(torch.ones(896, dtype=torch.bfloat16))
    o16 = torch.optim.AdamW([p16], lr=lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    g = _gen(SEED + 4242)
    for _ in range(steps):
        p16.grad = (torch.randn(896, generator=g) + 1.0).to(torch.bfloat16)
        o16.step()
    return {"lr": lr, "steps": steps, "note": "RMSNorm-like weights initialised at 1.0",
            "frac_changed_from_1": round((p16.detach() != 1).float().mean().item(), 4)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=REPO / "results/bf16_rounding/measurement.json")
    args = ap.parse_args()
    torch.set_num_threads(min(8, torch.get_num_threads()))
    out = {
        "torch": torch.__version__, "seed": SEED, "device": "cpu",
        "assumptions": {"weights": "Gaussian, Qwen2.5-0.5B shapes", "lora": "r=64, alpha=128 (scaling 2)",
                        "adam": "AdamW fused, betas (0.9, 0.95), wd 0.01, constant lr, 100 steps, "
                                "gradient = mean*snr + unit noise"},
        "part_a_lora_merge": part_a(),
        "part_b_soup": part_b(),
        "part_c_full_bf16_adamw": part_c(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
