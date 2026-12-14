"""Offline, zero-download measurement of actual |w| magnitude buckets on a local bf16 safetensors checkpoint.

Requires only `numpy` (no `torch` or network). Converts raw little-endian bf16 bytes to float32 via bit shift
(`uint16 << 16`) and reports exact parameter counts, RMS, and bucket shares against the bf16 AdamW swamping
thresholds (`|w| < 2^-8` for lr ~ 1e-5, `|w| < 2^-7` for lr ~ 2e-5).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DEFAULT_CKPT = REPO / "checkpoints/release/bf16/model.safetensors"
DEFAULT_OUT = REPO / "results/bf16_rounding/local_0.5b_weights.json"
MAG_BUCKETS: tuple[float, ...] = (0.0, 2 ** -10, 2 ** -8, 2 ** -6, 2 ** -4, math.inf)


def classify_tensor_group(name: str) -> str:
    if "norm" in name:
        return "norm"
    if "embed" in name:
        return "embed"
    if name.endswith(".bias"):
        return "bias"
    return "linear_2d"


def inspect_bf16_safetensors(path: Path, *, include_sha256: bool = True) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    def empty_acc() -> dict[str, Any]:
        return {
            "n": 0,
            "tensors": 0,
            "sum_sq": 0.0,
            "buckets": [0] * (len(MAG_BUCKETS) - 1),
            "lt_2m8": 0,
            "lt_2m7": 0,
            "eq_zero": 0,
        }

    groups = {k: empty_acc() for k in ("all", "linear_2d", "embed", "norm", "bias")}
    per_proj: dict[str, dict[str, Any]] = {}
    dtypes: set[str] = set()

    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        data_start = 8 + hlen
        for name, info in sorted(hdr.items()):
            if name == "__metadata__":
                continue
            dtype = info["dtype"]
            dtypes.add(dtype)
            if dtype != "BF16":
                raise ValueError(f"Expected BF16 tensor for {name}, got {dtype}")
            start, end = info["data_offsets"]
            f.seek(data_start + start)
            raw = f.read(end - start)
            u16 = np.frombuffer(raw, dtype="<u2")
            vals = (u16.astype(np.uint32) << 16).view(np.float32)
            absv = np.abs(vals)
            n = int(vals.size)
            ssq = float(np.dot(vals.astype(np.float64), vals.astype(np.float64)))
            bcounts = [int(np.count_nonzero((absv >= lo) & (absv < hi))) for lo, hi in zip(MAG_BUCKETS[:-1], MAG_BUCKETS[1:])]
            lt8 = int(np.count_nonzero(absv < 2 ** -8))
            lt7 = int(np.count_nonzero(absv < 2 ** -7))
            eqz = int(np.count_nonzero(absv == 0.0))

            gname = classify_tensor_group(name)
            for key in ("all", gname):
                a = groups[key]
                a["n"] += n
                a["tensors"] += 1
                a["sum_sq"] += ssq
                for i, c in enumerate(bcounts):
                    a["buckets"][i] += c
                a["lt_2m8"] += lt8
                a["lt_2m7"] += lt7
                a["eq_zero"] += eqz

            if gname == "linear_2d":
                proj = name.rsplit(".", 2)[-2] if "." in name else name
                p = per_proj.setdefault(proj, empty_acc())
                p["n"] += n
                p["tensors"] += 1
                p["sum_sq"] += ssq
                for i, c in enumerate(bcounts):
                    p["buckets"][i] += c
                p["lt_2m8"] += lt8
                p["lt_2m7"] += lt7
                p["eq_zero"] += eqz

    def summarize(a: dict[str, Any]) -> dict[str, Any]:
        n = a["n"]
        rms = math.sqrt(a["sum_sq"] / n) if n else 0.0
        bucket_rows = [
            {
                "abs_w_range": [lo, None if math.isinf(hi) else hi],
                "count": c,
                "share": round(c / n, 4) if n else 0.0,
            }
            for lo, hi, c in zip(MAG_BUCKETS[:-1], MAG_BUCKETS[1:], a["buckets"])
        ]
        return {
            "tensors": a["tensors"],
            "elements": n,
            "rms": round(rms, 6),
            "frac_lt_2m8": round(a["lt_2m8"] / n, 4) if n else 0.0,
            "frac_ge_2m8": round(1.0 - a["lt_2m8"] / n, 4) if n else 0.0,
            "frac_lt_2m7": round(a["lt_2m7"] / n, 4) if n else 0.0,
            "frac_ge_2m7": round(1.0 - a["lt_2m7"] / n, 4) if n else 0.0,
            "frac_zero": round(a["eq_zero"] / n, 6) if n else 0.0,
            "by_abs_weight": bucket_rows,
        }

    file_sha = None
    if include_sha256:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        file_sha = h.hexdigest()

    return {
        "checkpoint": str(path.relative_to(REPO)) if path.is_relative_to(REPO) else str(path),
        "bytes": path.stat().st_size,
        "sha256": file_sha,
        "dtypes": sorted(dtypes),
        "groups": {k: summarize(v) for k, v in groups.items()},
        "linear_projections": {k: summarize(v) for k, v in sorted(per_proj.items())},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    rep = inspect_bf16_safetensors(args.checkpoint)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    for name, g in rep["groups"].items():
        print(
            f"{name:10s} n={g['elements']:11d} rms={g['rms']:.5f} "
            f"|w|<2^-8={g['frac_lt_2m8']*100:5.2f}% |w|>=2^-8={g['frac_ge_2m8']*100:5.2f}% "
            f"|w|<2^-7={g['frac_lt_2m7']*100:5.2f}%"
        )
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
