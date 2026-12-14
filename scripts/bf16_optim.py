"""Training precision for the Colab SFT, GRPO and soup scripts: fp32 master weights or Kahan-compensated bf16 AdamW.

Full-bf16 AdamW (`bf16_pure`, the v3 setting) rounds each update into the bf16 weight. At lr 1e-5 most updates are
smaller than half a bf16 step, so they are discarded: weights with |w| >= 2^-8 and RMSNorm weights at 1.0 never move
(results/round4_bf16_rounding.md). Two fixes, chosen with `--precision`:

* `fp32_master_bf16`: trainable weights, gradients and AdamW state in fp32; forward, rollouts and evaluation run under
  bf16 autocast. 16 bytes per parameter (0.5B on a 22 GB L4, 1.5B on an A100).
* `bf16_kahan`: weights and AdamW moments stay bf16, plus one 2-byte compensation buffer per parameter holding the
  bits rounding removed (int16), so updates apply to an exact fp32 master weight. 10 bytes per parameter (1.5B full
  fine-tuning on a 22 GB L4). The bf16 weight is always the nearest bf16 value of the master.

`bf16_pure` reproduces v3. LoRA keeps its frozen bf16 base and fp32 adapters, so it always resolves to `bf16_pure`.
Pure PyTorch; no new dependencies.
"""

from __future__ import annotations

import contextlib
import json
import math
from pathlib import Path
from typing import Callable, Iterable

import torch

PRECISIONS = ("fp32_master_bf16", "bf16_kahan", "bf16_pure")
PRECISION_CHOICES = ("auto",) + PRECISIONS
FP32_WEIGHTS_FILE = "master_fp32.safetensors"

# Static GPU bytes per parameter: weights + gradients + AdamW moments (+ Kahan buffer).
BYTES_PER_PARAM = {"fp32_master_bf16": 16, "bf16_kahan": 10, "bf16_pure": 8}
# Share of VRAM the static footprint may take; the rest is activations, KV cache, the autocast weight cache and
# the GRPO reference model during its forward pass.
STATIC_VRAM_SHARE = 0.70
# A bf16 moment buffer needs (1 - beta) >= 2^-6, or the EMA update is lost to rounding and the moment freezes.
MIN_BF16_EMA_RATE = 2.0 ** -6


# ---------------------------------------------------------------- precision choice


def resolve_precision(requested: str, *, lora: bool, n_params: int, vram_gb: float, bf16_ok: bool = True) -> str:
    """Pick the training precision. `auto`: fp32 master weights when their static footprint fits, else Kahan bf16."""
    if requested not in PRECISION_CHOICES:
        raise ValueError(f"unknown precision {requested!r}; choose from {PRECISION_CHOICES}")
    if lora:
        if requested not in ("auto", "bf16_pure"):
            raise ValueError(f"--precision {requested} does not apply to LoRA (frozen bf16 base, fp32 adapters); "
                             "use auto or bf16_pure")
        return "bf16_pure"
    if requested != "bf16_pure" and not bf16_ok:
        raise ValueError(f"--precision {requested} needs a bf16 GPU (L4 or A100); use bf16_pure on this device")
    if requested != "auto":
        return requested
    fits = BYTES_PER_PARAM["fp32_master_bf16"] * n_params <= STATIC_VRAM_SHARE * vram_gb * 1024 ** 3
    return "fp32_master_bf16" if fits else "bf16_kahan"


def train_dtype(precision: str, low_dtype):
    """dtype for the trainable weights: fp32 for master weights, else the GPU's 16-bit dtype."""
    return torch.float32 if precision == "fp32_master_bf16" else low_dtype


def autocast_factory(precision: str, device) -> Callable[[], contextlib.AbstractContextManager]:
    """A zero-argument factory of the forward context: bf16 autocast for fp32 master weights, else a no-op.

    Works on CPU (CPU autocast supports bf16), so the same code path is testable without CUDA.
    """
    dev_type = torch.device(device).type
    if precision == "fp32_master_bf16":
        return lambda: torch.autocast(device_type=dev_type, dtype=torch.bfloat16)
    return contextlib.nullcontext


def static_footprint_gb(precision: str, n_params: int) -> float:
    return BYTES_PER_PARAM[precision] * n_params / 1024 ** 3


def load_dtype_for(requested: str, *, lora: bool, low_dtype):
    """dtype to load the trainable model in before `resolve_precision` (which needs the parameter count).

    Loading a bf16 checkpoint in fp32 and casting the parameters back is lossless.
    """
    return torch.float32 if not lora and requested in ("auto", "fp32_master_bf16") else low_dtype


def cast_parameters_(model, dtype) -> None:
    """Cast parameters only. Buffers keep their dtype (e.g. the fp32 rotary `inv_freq`), and a tied weight
    stays one Parameter object."""
    with torch.no_grad():
        for p in model.parameters():
            if p.is_floating_point() and p.dtype != dtype:
                p.data = p.data.to(dtype)


# ---------------------------------------------------------------- optimizer


def split_master(master: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Split fp32 weights into (bf16 bit pattern, int16 residual) with no loss.

    The bf16 half is the fp32 value rounded to nearest (ties away from zero). The int16 half is the signed
    distance, in fp32 bit-pattern units, from that bf16 value back to the fp32 value. `join_master` inverts it
    exactly, so the pair stores a full fp32 master weight in the same 4 bytes.
    """
    bits = master.contiguous().view(torch.int32)
    lo = bits & 0xFFFF                   # low 16 bits, 0..65535
    up = lo >> 15                        # 1 when the low half is >= 0x8000: round the magnitude up
    hi = (bits >> 16) + up               # arithmetic shift keeps the sign; +1 raises the magnitude for either sign
    return hi.to(torch.int16), (lo - (up << 16)).to(torch.int16)


def join_master(p_bf16: torch.Tensor, lo16: torch.Tensor) -> torch.Tensor:
    """Exact fp32 weights from a bf16 tensor and its int16 residual (see `split_master`)."""
    bits = (p_bf16.contiguous().view(torch.int16).to(torch.int32) << 16) + lo16.to(torch.int32)
    return bits.view(torch.float32)


class KahanAdamW(torch.optim.Optimizer):
    """AdamW for bf16 parameters with exact Kahan compensation of the weight updates.

    Matches `torch.optim.AdamW` (bias-corrected moments, `eps` added after the bias-corrected square root, decoupled
    weight decay `p <- p * (1 - lr * wd)`). The compensation buffer `master_lo` (int16, one per parameter, the
    same 2 bytes as a bf16 buffer) holds the bits that rounding removed from the fp32 master weight, so the
    update is applied to the exact fp32 master and `p` is always its nearest bf16 value. Each step computes in
    fp32 chunk by chunk and stores the moments in bf16.

    A bf16 compensation buffer was measured first and rejected: once it nears half a bf16 step of `p` it rounds
    away small updates itself. RMSNorm weights at 1.0 kept 35-45% of the fp32 update norm over 1000 steps at
    lr 1e-6 to 3e-6 (100% after 100 steps). The int16 residual is lossless.

    The moments match the parameter dtype and `load_state_dict()` restores `master_lo` as int16 bits, so a resumed
    run continues bit for bit. fp32 parameters get the plain fp32 update (no buffer).
    """

    def __init__(self, params: Iterable, lr: float = 1e-3, betas: tuple[float, float] = (0.9, 0.999),
                 eps: float = 1e-8, weight_decay: float = 1e-2, *, chunk_numel: int = 1 << 24) -> None:
        if lr < 0.0:
            raise ValueError(f"invalid learning rate {lr}")
        if eps <= 0.0:
            raise ValueError(f"invalid eps {eps}")
        if not (0.0 <= betas[0] < 1.0 and 0.0 <= betas[1] < 1.0):
            raise ValueError(f"invalid betas {betas}")
        if weight_decay < 0.0:
            raise ValueError(f"invalid weight_decay {weight_decay}")
        if chunk_numel <= 0:
            raise ValueError(f"invalid chunk_numel {chunk_numel}")
        super().__init__(params, dict(lr=lr, betas=tuple(betas), eps=eps, weight_decay=weight_decay))
        self.chunk_numel = int(chunk_numel)
        for group in self.param_groups:
            for p in group["params"]:
                if p.dtype == torch.float16:
                    raise ValueError("KahanAdamW supports bf16 or fp32 parameters, not fp16 (moment underflow)")
                if p.dtype == torch.bfloat16 and min(1.0 - b for b in group["betas"]) < MIN_BF16_EMA_RATE:
                    raise ValueError(f"betas {group['betas']} need 1 - beta >= 2^-6 for bf16 moments; "
                                     "use --precision fp32_master_bf16 for beta2 close to 1")

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, (beta1, beta2), eps, wd = group["lr"], group["betas"], group["eps"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise RuntimeError("KahanAdamW does not support sparse gradients")
                state = self.state[p]
                if not state:
                    state["step"] = torch.tensor(0.0, dtype=torch.float32)
                    state["exp_avg"] = torch.zeros_like(p, memory_format=torch.contiguous_format)
                    state["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.contiguous_format)
                    if p.dtype == torch.bfloat16:
                        state["master_lo"] = torch.zeros_like(p, dtype=torch.int16,
                                                              memory_format=torch.contiguous_format)
                state["step"] += 1.0
                t = float(state["step"].item())
                hp = {"lr": float(lr), "beta1": float(beta1), "beta2": float(beta2), "eps": float(eps), "wd": float(wd),
                      "step_size": float(lr) / (1.0 - beta1 ** t), "bc2_sqrt": math.sqrt(1.0 - beta2 ** t)}
                lo = state.get("master_lo")
                tensors = [p, p.grad, state["exp_avg"], state["exp_avg_sq"]] + ([lo] if lo is not None else [])
                if all(x.is_contiguous() for x in tensors):
                    flat = [x.view(-1) for x in tensors]
                    for s in range(0, flat[0].numel(), self.chunk_numel):
                        _adamw_chunk(*(x[s:s + self.chunk_numel] for x in flat), **hp)
                else:
                    _adamw_chunk(*tensors, **hp)
        return loss

    def load_state_dict(self, state_dict: dict) -> None:
        """Load as `torch.optim.Optimizer` does, but restore `master_lo` as int16 bits.

        The base class casts every state tensor of a floating-point parameter to the parameter's dtype, which would
        turn the int16 residual into bf16 numbers. Parameters are matched by order, as in the base class.
        """
        lo = {i: st["master_lo"] for i, st in state_dict["state"].items() if "master_lo" in st}
        stripped = {**state_dict, "state": {i: {k: v for k, v in st.items() if k != "master_lo"}
                                            for i, st in state_dict["state"].items()}}
        super().load_state_dict(stripped)
        saved_ids = [i for g in state_dict["param_groups"] for i in g["params"]]
        params = [p for g in self.param_groups for p in g["params"]]
        for i, p in zip(saved_ids, params):
            if i in lo:
                if p.dtype != torch.bfloat16:
                    raise ValueError(f"master_lo for parameter {i} requires a bfloat16 parameter, got {p.dtype}")
                if lo[i].dtype != torch.int16 or lo[i].shape != p.shape:
                    raise ValueError(f"master_lo for parameter {i} must be int16 with shape {tuple(p.shape)}")
                self.state[p]["master_lo"] = lo[i].to(device=p.device, copy=True)

    def master_weight(self, p: torch.Tensor) -> torch.Tensor:
        """The exact fp32 master value of parameter `p` (a new tensor on `p`'s device)."""
        lo = self.state.get(p, {}).get("master_lo")
        if lo is None:
            return p.detach().to(torch.float32, copy=True)
        return join_master(p.detach(), lo)


def _adamw_chunk(p, g, m, v, lo=None, *, lr, beta1, beta2, eps, wd, step_size, bc2_sqrt) -> None:
    """One AdamW step on matching views, computed in fp32, written back in place in the stored dtypes.

    Working copies are explicit (`copy=True`): for fp32 tensors `.float()` would alias the stored state.
    """
    f32 = torch.float32
    g32 = g.float()  # read only
    m32 = m.to(f32, copy=True).mul_(beta1).add_(g32, alpha=1.0 - beta1)
    v32 = v.to(f32, copy=True).mul_(beta2).addcmul_(g32, g32, value=1.0 - beta2)
    m.copy_(m32)
    v.copy_(v32)
    del g32
    master = join_master(p, lo) if lo is not None else p.to(f32, copy=True)
    if wd != 0.0:
        master.mul_(1.0 - lr * wd)
    master.addcdiv_(m32, v32.sqrt_().div_(bc2_sqrt).add_(eps), value=-step_size)
    if lo is None:
        p.copy_(master)
        return
    hi, lo_new = split_master(master)
    p.copy_(hi.view(torch.bfloat16))  # nearest bf16 value of the new master weight
    lo.copy_(lo_new)                  # the bits rounding removed, kept exactly


# ---------------------------------------------------------------- optimizer factory and fp32 weights


def make_optimizer(precision: str, params: list, *, lr: float, betas=(0.9, 0.95), weight_decay: float = 0.01):
    """`bf16_kahan` gets KahanAdamW; the other precisions keep the historical (fused when possible) torch AdamW."""
    if precision == "bf16_kahan":
        return KahanAdamW(params, lr=lr, betas=betas, weight_decay=weight_decay)
    try:
        return torch.optim.AdamW(params, lr=lr, betas=betas, weight_decay=weight_decay, fused=True)
    except Exception:
        return torch.optim.AdamW(params, lr=lr, betas=betas, weight_decay=weight_decay)


def fp32_master_state(model, optimizer=None) -> dict:
    """fp32 CPU copies of every parameter: the fp32 master weights, or KahanAdamW's exact master weights.

    Uses `named_parameters()`, which lists a tied weight (embed_tokens / lm_head) once.
    """
    out = {}
    with torch.no_grad():
        for name, p in model.named_parameters():
            w = optimizer.master_weight(p) if isinstance(optimizer, KahanAdamW) else p.detach().float()
            out[name] = w.to("cpu").contiguous()
    return out


def save_fp32_weights(state: dict, path: Path, *, precision: str) -> None:
    from safetensors.torch import save_file

    save_file(state, str(path), metadata={"format": "pt", "precision": precision})


def load_fp32_weights(path: Path) -> dict:
    from safetensors.torch import load_file

    return load_file(str(path))


def want_fp32_weights(mode: str, precision: str) -> bool:
    """`--save-fp32-weights`: auto saves them for fp32 master weights; always adds Kahan's `p + comp`."""
    if mode not in ("auto", "always", "never"):
        raise ValueError(f"unknown --save-fp32-weights {mode!r}")
    if mode == "never" or precision == "bf16_pure":
        return False
    return mode == "always" or precision == "fp32_master_bf16"


# ---------------------------------------------------------------- bf16 Hugging Face checkpoints


def low_precision_state_dict(model, dtype=torch.bfloat16) -> dict:
    """The model's state dict in `dtype`, keeping tied tensors (embed_tokens / lm_head) as one shared tensor."""
    cache: dict = {}
    out = {}
    for k, v in model.state_dict().items():
        if not torch.is_tensor(v) or not v.is_floating_point() or v.dtype == dtype:
            out[k] = v
            continue
        key = (v.data_ptr(), tuple(v.shape), tuple(v.stride()))
        if key not in cache:
            cache[key] = v.detach().to(dtype)
        out[k] = cache[key]
    return out


def save_bf16_pretrained(model, out_dir: Path, dtype=torch.bfloat16) -> None:
    """Save a Hugging Face checkpoint in `dtype` for deployment, whatever the training dtype.

    A model already in `dtype` is saved exactly as before. An fp32 master model is converted on save (the live
    weights are untouched) and `config.json` records `dtype` rather than the fp32 training dtype.
    """
    out_dir = Path(out_dir)
    if all(p.dtype == dtype for p in model.parameters() if p.is_floating_point()):
        model.save_pretrained(out_dir)
        return
    model.save_pretrained(out_dir, state_dict=low_precision_state_dict(model, dtype))
    cfg_path = out_dir / "config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        name = str(dtype).split(".")[-1]
        keys = [k for k in ("torch_dtype", "dtype") if k in cfg] or ["torch_dtype"]
        for k in keys:
            cfg[k] = name
        cfg_path.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
