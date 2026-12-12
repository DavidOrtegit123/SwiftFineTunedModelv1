"""Pure-PyTorch LoRA utilities for memory-safe bf16 SFT & GRPO on 22 GB L4 GPUs.

Zero external PEFT dependency:
  - Wraps target nn.Linear layers (q/k/v/o/gate/up/down_proj) with fp32 LoRA adapters
    on top of frozen bf16 base weights (~8 GB static VRAM for 3B @ r=64).
  - Supports `disable_lora(model)` context manager so GRPO computes exact frozen
    reference-model logprobs with zero extra GPU/CPU memory or offload overhead.
  - Supports non-destructive `save_merged_pretrained(model, out_dir)` for mid-training
    best-val checkpointing, plus `merge_lora_inplace(model)` for fast post-training eval.
"""

from __future__ import annotations

import contextlib
import math
from pathlib import Path
from typing import Iterable, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_LORA_TARGETS: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


class LoRALinear(nn.Module):
    """Drop-in LoRA wrapper around a frozen nn.Linear layer (fp32 master adapter weights)."""

    def __init__(self, base: nn.Linear, r: int = 64, alpha: float = 128.0, dropout: float = 0.0) -> None:
        super().__init__()
        if r <= 0:
            raise ValueError(f"LoRA rank r must be > 0, got {r}")
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.in_features = base.in_features
        self.out_features = base.out_features
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(r)
        self.adapter_enabled = True

        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty((self.r, self.in_features), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.r), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.adapter_enabled:
            return out
        x_in = self.dropout(x).float()
        delta = F.linear(F.linear(x_in, self.lora_A), self.lora_B) * self.scaling
        return out + delta.to(out.dtype)

    @torch.no_grad()
    def merged_weight(self) -> torch.Tensor:
        """Return base.weight + scaling * (lora_B @ lora_A) in base.weight.dtype."""
        w = self.base.weight.detach().float()
        delta = (self.lora_B.detach().float() @ self.lora_A.detach().float()) * self.scaling
        return (w + delta).to(self.base.weight.dtype)


def apply_lora(
    model: nn.Module,
    *,
    r: int = 64,
    alpha: float = 128.0,
    dropout: float = 0.0,
    target_modules: Iterable[str] = DEFAULT_LORA_TARGETS,
) -> tuple[int, int]:
    """Freeze all base parameters and wrap matching nn.Linear leaves in LoRALinear.

    Returns `(n_wrapped_modules, n_trainable_params)`.
    """
    targets = set(target_modules)
    for p in model.parameters():
        p.requires_grad_(False)

    to_replace: list[tuple[nn.Module, str, nn.Linear]] = []
    for full_name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            leaf = full_name.rsplit(".", 1)[-1]
            if leaf in targets:
                parent_name = full_name.rsplit(".", 1)[0] if "." in full_name else ""
                parent = model.get_submodule(parent_name) if parent_name else model
                to_replace.append((parent, leaf, mod))

    if not to_replace:
        raise ValueError(f"No nn.Linear modules matched targets {sorted(targets)}")

    for parent, leaf, lin in to_replace:
        setattr(parent, leaf, LoRALinear(lin, r=r, alpha=alpha, dropout=dropout))

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return len(to_replace), n_trainable


def trainable_parameters(model: nn.Module) -> list[nn.Parameter]:
    return [p for p in model.parameters() if p.requires_grad]


def enable_grad_checkpointing(model: nn.Module) -> None:
    """Enable gradient checkpointing safely for both full-FT and frozen-base LoRA models."""
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()


@contextlib.contextmanager
def disable_lora(model: nn.Module) -> Iterator[None]:
    """Temporarily disable all LoRALinear adapters to run the exact frozen base/ref model."""
    lora_mods = [m for m in model.modules() if isinstance(m, LoRALinear)]
    prev = [m.adapter_enabled for m in lora_mods]
    try:
        for m in lora_mods:
            m.adapter_enabled = False
        yield
    finally:
        for m, state in zip(lora_mods, prev):
            m.adapter_enabled = state


@torch.no_grad()
def merged_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Build a clean standard Hugging Face CPU state_dict with all LoRA adapters folded in.

    Non-destructive: leaves the live LoRA model and its fp32 adapter weights untouched.
    Preserves tied-weight sharing (e.g. embed_tokens <-> lm_head) without duplicating memory.
    """
    lora_prefixes: dict[str, LoRALinear] = {
        name: mod for name, mod in model.named_modules() if isinstance(mod, LoRALinear)
    }
    raw_sd = model.state_dict()
    merged: dict[str, torch.Tensor] = {}
    cpu_cache: dict[tuple[int, tuple[int, ...], torch.dtype], torch.Tensor] = {}

    def _to_cpu_shared(t: torch.Tensor) -> torch.Tensor:
        key = (t.data_ptr(), tuple(t.shape), t.dtype)
        if key not in cpu_cache:
            cpu_cache[key] = t.detach().cpu()
        return cpu_cache[key]

    skip_keys: set[str] = set()
    for prefix, mod in lora_prefixes.items():
        w_key = f"{prefix}.base.weight"
        b_key = f"{prefix}.base.bias"
        a_key = f"{prefix}.lora_A"
        b_lora_key = f"{prefix}.lora_B"
        skip_keys.update((w_key, b_key, a_key, b_lora_key))
        merged[f"{prefix}.weight"] = mod.merged_weight().cpu()
        if mod.base.bias is not None:
            merged[f"{prefix}.bias"] = _to_cpu_shared(mod.base.bias)

    for k, v in raw_sd.items():
        if k in skip_keys:
            continue
        merged[k] = _to_cpu_shared(v)

    return merged


@torch.no_grad()
def save_merged_pretrained(model: nn.Module, save_dir: Path | str) -> None:
    """Save a LoRA-wrapped HF model as a standard merged bf16 PreTrainedModel checkpoint."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    has_lora = any(isinstance(m, LoRALinear) for m in model.modules())
    if not has_lora:
        model.save_pretrained(save_dir)
        return
    sd = merged_state_dict(model)
    model.save_pretrained(save_dir, state_dict=sd)


@torch.no_grad()
def merge_lora_inplace(model: nn.Module) -> int:
    """Fold all LoRALinear adapters directly into their nn.Linear weights and unwrap them."""
    to_unwrap: list[tuple[nn.Module, str, LoRALinear]] = []
    for full_name, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            parent_name, leaf = full_name.rsplit(".", 1) if "." in full_name else ("", full_name)
            parent = model.get_submodule(parent_name) if parent_name else model
            to_unwrap.append((parent, leaf, mod))

    for parent, leaf, lora_mod in to_unwrap:
        lora_mod.base.weight.data.copy_(lora_mod.merged_weight())
        setattr(parent, leaf, lora_mod.base)
    return len(to_unwrap)
