"""Crash-safe training state and backups for the Colab SFT and GRPO scripts.

The filesystem and bookkeeping helpers here need no torch, so they are unit-tested locally. The torch helpers import
torch lazily.

* `replace_dir` swaps a fully written directory into place. After a crash at any point, either the new or the previous
  complete copy survives (`dst`, or `dst.old` while the swap is in progress). `resolve_dir` finds it.
* `safe_mirror` copies a checkpoint to a backup location without deleting the previous backup first. If the copy fails
  or space is short, the previous backup is left untouched.
* `save_train_state` and `load_train_state` persist everything an exact resume needs: trainable weights, optimizer,
  scheduler and RNG state (through an injected saver) plus JSON metadata with a config fingerprint. A resume with a
  different configuration is refused.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
from pathlib import Path
from typing import Any, Callable

COMPLETE = "COMPLETE.json"
STATE_FILE = "state.pt"
META_FILE = "meta.json"
FORMAT = 1


class ResumeMismatch(RuntimeError):
    """A saved state exists but was produced by a different configuration."""


# ---------------------------------------------------------------- atomic directories

def _files(d: Path) -> dict[str, int]:
    return {str(p.relative_to(d)): p.stat().st_size for p in sorted(d.rglob("*")) if p.is_file() and p.name != COMPLETE}


def write_complete(d: Path) -> None:
    """Record every file and its size. Written last, so its presence means the directory is whole."""
    (d / COMPLETE).write_text(json.dumps({"files": _files(d)}, sort_keys=True))


def is_complete(d: Path) -> bool:
    m = d / COMPLETE
    if not d.is_dir() or not m.is_file():
        return False
    try:
        return json.loads(m.read_text())["files"] == _files(d)
    except (ValueError, KeyError):
        return False


def _old(dst: Path) -> Path:
    return dst.with_name(dst.name + ".old")


def replace_dir(tmp: Path, dst: Path) -> None:
    """Move the complete directory `tmp` to `dst`, keeping the previous `dst` as `dst.old` until the swap is done."""
    if not is_complete(tmp):
        raise RuntimeError(f"refusing to install incomplete directory {tmp}")
    old = _old(dst)
    if old.exists() and dst.exists():
        shutil.rmtree(old)  # a stale copy from an earlier finished swap; dst is the newer complete copy
    if dst.exists():
        os.replace(dst, old)
    os.replace(tmp, dst)
    if old.exists():
        shutil.rmtree(old)


def resolve_dir(dst: Path) -> Path | None:
    """The newest complete copy: `dst`, else `dst.old` (a crash mid-swap), else None."""
    for d in (dst, _old(dst)):
        if is_complete(d):
            return d
    return None


def resolve_checkpoint_dir(dst: Path) -> Path | None:
    """Resolve an atomic checkpoint directory (`dst` or `dst.old`), with fallback for legacy pre-manifest checkpoints."""
    found = resolve_dir(dst)
    if found is not None:
        return found
    if dst.is_dir() and not (dst / COMPLETE).exists() and (dst / "config.json").is_file():
        return dst
    return None


def atomic_write_dir(dst: Path, build: Callable[[Path], None]) -> None:
    """Build a directory in a temporary sibling, mark it complete, then swap it in."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    for stale in dst.parent.glob(f"{dst.name}.tmp-*"):
        shutil.rmtree(stale, ignore_errors=True)  # left by a crashed earlier process
    tmp = dst.with_name(f"{dst.name}.tmp-{os.getpid()}")
    tmp.mkdir()
    build(tmp)
    write_complete(tmp)
    replace_dir(tmp, dst)


def safe_mirror(src: Path, dst: Path, *, reserve_bytes: int = 512 * 1024 * 1024,
                free_bytes: Callable[[Path], int] | None = None) -> tuple[bool, str]:
    """Copy `src` to `dst` without deleting an existing `dst` first. Returns (mirrored, message).

    Both copies must fit at once, because the previous backup is kept until the new one is complete. Otherwise the
    mirror is skipped and the previous backup stays intact.
    """
    need = sum(p.stat().st_size for p in src.rglob("*") if p.is_file())
    dst.parent.mkdir(parents=True, exist_ok=True)
    for stale in dst.parent.glob(f"{dst.name}.partial-*"):
        shutil.rmtree(stale, ignore_errors=True)
    free = (free_bytes or (lambda p: shutil.disk_usage(p).free))(dst.parent)
    if free < need + reserve_bytes:
        return False, (f"skipped mirror: {free / 1e9:.1f} GB free < {(need + reserve_bytes) / 1e9:.1f} GB needed; "
                       f"previous backup at {dst} left intact")
    tmp = dst.with_name(f"{dst.name}.partial-{os.getpid()}")
    try:
        shutil.copytree(src, tmp)
        write_complete(tmp)
        if _files(tmp) != _files(src):
            raise OSError("mirror size check failed")
        replace_dir(tmp, dst)
    except OSError as e:
        shutil.rmtree(tmp, ignore_errors=True)
        return False, f"mirror failed ({e}); previous backup at {dst} left intact"
    return True, f"mirrored {src} to {dst}"


def restore_from_backup(state_dir: Path, backup_state: Path | None) -> bool:
    """On a fresh VM the local directory is gone: copy the newest complete backup in. Never overwrites a complete local copy."""
    if backup_state is None or resolve_dir(state_dir) is not None:
        return False
    src = resolve_dir(backup_state)
    if src is None:
        return False

    def _copy(tmp: Path) -> None:
        for p in sorted(src.rglob("*")):
            if p.is_file() and p.name != COMPLETE:
                rel = p.relative_to(src)
                out = tmp / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, out)

    atomic_write_dir(state_dir, _copy)
    return True


# ---------------------------------------------------------------- deterministic bookkeeping

def python_rng_state(rng: random.Random) -> list:
    v, internal, gauss = rng.getstate()
    return [v, list(internal), gauss]


def set_python_rng_state(rng: random.Random, state: list) -> None:
    rng.setstate((state[0], tuple(state[1]), state[2]))


def epoch_order(n: int, seed: int, epoch: int) -> list[int]:
    """Indices for `epoch`, identical to shuffling the same list in place with Random(seed + e) for e = 1..epoch."""
    order = list(range(n))
    for e in range(1, epoch + 1):
        random.Random(seed + e).shuffle(order)
    return order


def queue_to_indices(queue: list[dict], items: list[dict]) -> list[int]:
    pos = {id(x): i for i, x in enumerate(items)}
    return [pos[id(x)] for x in queue]


def indices_to_queue(idx: list[int], items: list[dict]) -> list[dict]:
    return [items[i] for i in idx]


def micro_batch_weights(token_counts: list[int], mode: str) -> list[float]:
    """Loss weights for gradient accumulation. `token`: each micro-batch's mean loss times its share of label tokens,
    so the step loss is the token mean over the whole step. `micro_batch`: the historical equal weights."""
    if not token_counts:
        return []
    if mode == "micro_batch":
        return [1.0 / len(token_counts)] * len(token_counts)
    if mode != "token":
        raise ValueError(f"unknown loss weighting {mode!r}")
    total = sum(token_counts)
    if total <= 0:
        raise ValueError("no label tokens in step")
    return [c / total for c in token_counts]


def track_token_weights(label_counts: list[int], multipliers: list[float]) -> list[float]:
    """Loss weights for one-row micro-batches under track-weighted token averaging.

    Row i's mean loss gets `label_counts[i] * multipliers[i] / sum_j(label_counts[j] * multipliers[j])` over the rows
    of the actual optimizer step (a partial final step included), so the step loss is the multiplier-weighted mean
    over every scored label token. With every multiplier 1 this equals `micro_batch_weights(counts, "token")`.
    """
    if len(label_counts) != len(multipliers):
        raise ValueError(f"{len(label_counts)} label counts but {len(multipliers)} multipliers")
    if not label_counts:
        return []
    for m in multipliers:
        if not isinstance(m, (int, float)) or isinstance(m, bool) or not math.isfinite(m) or m <= 0:
            raise ValueError(f"track loss multiplier must be finite and positive, got {m!r}")
    for c in label_counts:
        if not isinstance(c, int) or isinstance(c, bool) or c <= 0:
            raise ValueError(f"every row needs at least one shifted label token, got {c!r}")
    scaled = [c * float(m) for c, m in zip(label_counts, multipliers)]
    total = sum(scaled)
    return [s / total for s in scaled]


def shifted_label_count(labels: list[int]) -> int:
    """Label tokens a causal LM loss scores: labels are shifted by one, so position 0 never counts."""
    return sum(1 for x in labels[1:] if x != -100)


def file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(config: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()


# ---------------------------------------------------------------- state save and load

def save_train_state(dst: Path, *, tensors: dict, meta: dict, saver: Callable[[Any, Path], None]) -> None:
    """Atomically write tensors (via `saver`, e.g. torch.save) and JSON metadata."""
    body = {**meta, "format": FORMAT}

    def build(tmp: Path) -> None:
        saver(tensors, tmp / STATE_FILE)
        (tmp / META_FILE).write_text(json.dumps(body, sort_keys=True))

    atomic_write_dir(dst, build)


def load_train_state(dst: Path, *, expected_fingerprint: str, loader: Callable[[Path], Any]) -> tuple[Any, dict] | None:
    """Return (tensors, meta) from the newest complete copy, None if there is none. Refuse a different config."""
    d = resolve_dir(dst)
    if d is None:
        return None
    meta = json.loads((d / META_FILE).read_text())
    if meta.get("format") != FORMAT or meta.get("fingerprint") != expected_fingerprint:
        raise ResumeMismatch(f"saved state in {d} was written by a different configuration; "
                             "use --resume never to start over or restore the original settings")
    return loader(d / STATE_FILE), meta


# ---------------------------------------------------------------- torch helpers (lazy import)

def trainable_state(model) -> dict:
    """CPU copies of every parameter that requires grad (LoRA adapters, or all weights in full fine-tuning)."""
    return {n: p.detach().to("cpu", copy=True) for n, p in model.named_parameters() if p.requires_grad}


def restore_trainable(model, state: dict) -> None:
    import torch

    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    if set(params) != set(state):
        raise ResumeMismatch("saved trainable parameters do not match the model")
    with torch.no_grad():
        for n, p in params.items():
            if tuple(p.shape) != tuple(state[n].shape):
                raise ResumeMismatch(f"shape mismatch for {n}")
            p.copy_(state[n].to(device=p.device, dtype=p.dtype))


def torch_rng_state() -> dict:
    import torch

    out = {"cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        out["cuda"] = torch.cuda.get_rng_state_all()
    return out


def set_torch_rng_state(state: dict) -> None:
    import torch

    torch.set_rng_state(state["cpu"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def torch_saver(obj: Any, path: Path) -> None:
    import torch

    torch.save(obj, path)


def torch_loader(path: Path) -> Any:
    import torch

    return torch.load(path, map_location="cpu", weights_only=False)


def lora_adapter_state(model) -> dict:
    """fp32 LoRA adapter weights by module name, saved before any bf16 merge so they can be re-merged or measured."""
    from scripts.lora_utils import LoRALinear

    return {name: {"A": m.lora_A.detach().cpu().clone(), "B": m.lora_B.detach().cpu().clone(),
                   "scaling": m.scaling, "r": m.r, "alpha": m.alpha}
            for name, m in model.named_modules() if isinstance(m, LoRALinear)}
