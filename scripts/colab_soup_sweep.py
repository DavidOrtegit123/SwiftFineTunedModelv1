"""Same-basin Model Soup sweep across alpha in {0.20, 0.30, 0.35, 0.50}.

Computes exact linear weight interpolation `(1 - alpha) * SFT + alpha * GRPO`
in float32 (cast back to bf16), evaluates each alpha on SwiftEval-25 &
HumanEval-Swift using Swift 6.4.3, saves ONLY the winning soup checkpoint to
disk + Google Drive, and bundles all scored results into a compact tarball.

When a parent checkpoint holds fp32 master weights (`master_fp32.safetensors`, saved by the SFT/GRPO scripts),
`--fp32-parents auto` interpolates from them instead of the bf16 weights; each must round to its checkpoint's bf16
weights. Each alpha reports how much of the intended move away from the SFT parent survives the bf16 cast
(`soup_bf16_cast`: realised alpha, norm ratio, cosine and `frac_delta_lost`, the share of moving elements whose
bf16 value stays equal to the SFT parent's).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import sys
import tarfile
import time
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from scripts.bf16_optim import FP32_WEIGHTS_FILE
from scripts.colab_phase2_sft import load_base_model, run_benchmark_eval
from scripts.train_state import atomic_write_dir, safe_mirror

STATS_CHUNK = 1 << 22


def p55(text: str) -> None:
    pad = " " * 55
    for line in text.splitlines():
        print(f"{pad}{line}", flush=True)


def load_parent_sources(ckpt_dir: Path, bf16_sd: dict, mode: str = "auto",
                        max_mismatch: float = 0.01) -> tuple[dict, str]:
    """Interpolation sources for one soup parent: its fp32 master weights when saved (`auto`), else `bf16_sd`.

    Every fp32 tensor must name a tensor of the checkpoint with the same shape and round to its bf16 weights
    (at most `max_mismatch` of elements may differ: Kahan rounding breaks ties away from zero), or ValueError.
    """
    if mode not in ("auto", "never"):
        raise ValueError(f"unknown --fp32-parents {mode!r}")
    path = Path(ckpt_dir) / FP32_WEIGHTS_FILE
    if mode == "never" or not path.is_file():
        return bf16_sd, "bf16"
    from safetensors.torch import load_file

    src = dict(bf16_sd)
    for k, v in load_file(str(path)).items():
        ref = bf16_sd.get(k)
        if ref is None or tuple(ref.shape) != tuple(v.shape):
            raise ValueError(f"{path}: {k} does not match a tensor of the checkpoint")
        frac = (v.to(ref.dtype) != ref).float().mean().item()
        if frac > max_mismatch:
            raise ValueError(f"{path}: {k} does not round to the checkpoint's weights ({frac:.2%} of elements differ)")
        src[k] = v.float()
    return src, "fp32"


def _new_cast_stats() -> dict:
    return {"elements": 0, "moving": 0, "lost": 0, "d2": 0.0, "r2": 0.0, "rd": 0.0, "rg": 0.0, "g2": 0.0}


def _add_cast_stats(acc: dict, s32, g32, blended, alpha: float, dtype) -> None:
    """Accumulate, in fp64, the intended move alpha * (G - S) against the realised move bf16(soup) - bf16(S)."""
    s, g, b = s32.reshape(-1), g32.reshape(-1), blended.reshape(-1)
    for i in range(0, s.numel(), STATS_CHUNK):
        sc, gc_, bc = s[i:i + STATS_CHUNK], g[i:i + STATS_CHUNK], b[i:i + STATS_CHUNK]
        base = sc.to(dtype)
        gd = gc_.double() - sc.double()
        intended = alpha * gd
        realised = bc.double() - base.double()
        moving = intended != 0
        acc["elements"] += sc.numel()
        acc["moving"] += int(moving.sum())
        acc["lost"] += int((moving & (bc == base)).sum())
        acc["d2"] += float(intended.square().sum())
        acc["r2"] += float(realised.square().sum())
        acc["rd"] += float((realised * intended).sum())
        acc["rg"] += float((realised * gd).sum())
        acc["g2"] += float(gd.square().sum())


def _finish_cast_stats(acc: dict, alpha: float) -> dict:
    d, r = math.sqrt(acc["d2"]), math.sqrt(acc["r2"])
    return {
        "intended_alpha": alpha,
        "realised_alpha": round(acc["rg"] / acc["g2"], 6) if acc["g2"] > 0 else None,
        "realised_norm_ratio": round(r / d, 6) if d > 0 else None,
        "delta_cosine": round(acc["rd"] / (r * d), 6) if r > 0 and d > 0 else None,
        "frac_delta_lost": round(acc["lost"] / acc["moving"], 6) if acc["moving"] else 0.0,
        "elements": acc["elements"],
        "moving_elements": acc["moving"],
    }


def interpolate_into(model, sd_sft: dict, sd_grpo: dict, alpha: float, dtype, *, stats: bool = False) -> dict | None:
    """Write `(1 - alpha) * SFT + alpha * GRPO` directly into `model` parameters in-place.

    With `stats`, also return how much of the intended move from the SFT parent survives the cast to `dtype`.
    """
    import torch

    acc = _new_cast_stats()
    with torch.no_grad():
        params_and_bufs = dict(model.named_parameters())
        params_and_bufs.update(dict(model.named_buffers()))
        for k, v_sft in sd_sft.items():
            target = params_and_bufs.get(k)
            if target is None:
                continue
            v_grpo = sd_grpo[k]
            if v_sft.is_floating_point():
                s32, g32 = v_sft.float(), v_grpo.float()
                blended = ((1.0 - alpha) * s32 + alpha * g32).to(dtype)
                target.data.copy_(blended)
                if stats:
                    _add_cast_stats(acc, s32, g32, blended, alpha, dtype)
            else:
                target.data.copy_(v_sft)
    return _finish_cast_stats(acc, alpha) if stats else None


def metric_score(rep: dict) -> tuple[float, float, float]:
    """Ranking key: prioritize combined SE+HE pass@1, then SE pass@5, then combined compile."""
    se = rep.get("benchmarks", {}).get("swifteval", {})
    he = rep.get("benchmarks", {}).get("humaneval_swift", {})
    se_p1 = float(se.get("pass_at_1", 0.0))
    he_p1 = float(he.get("pass_at_1", 0.0))
    se_p5 = float(se.get("pass_at_5", 0.0))
    comp = float(se.get("compile_rate", 0.0)) + float(he.get("compile_rate", 0.0))
    return (round(se_p1 + he_p1, 6), round(se_p5, 6), round(comp, 6))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft-ckpt", type=Path, required=True)
    ap.add_argument("--grpo-ckpt", type=Path, required=True)
    ap.add_argument("--tag-prefix", required=True, help="e.g. swiftcoder-1.5b-soup")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.20, 0.30, 0.35, 0.50])
    ap.add_argument("--thinking", choices=["off", "on"], default="off")
    ap.add_argument("--out-best-ckpt", type=Path, default=Path("/content/checkpoints/soup_best"))
    ap.add_argument("--results-dir", type=Path, default=Path("/content/results"))
    ap.add_argument("--backup-dir", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--fp32-parents", choices=["auto", "never"], default="auto",
                    help=f"auto: interpolate from a parent's {FP32_WEIGHTS_FILE} when present; never: bf16 weights.")
    args = ap.parse_args()

    import torch
    from transformers import AutoTokenizer

    assert torch.cuda.is_available(), "CUDA GPU required!"
    device = torch.device("cuda")
    bf16_ok = torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16_ok else torch.float16

    t0 = time.time()
    print(f"=== Model Soup Sweep: SFT={args.sft_ckpt} | GRPO={args.grpo_ckpt} | alphas={args.alphas} ===", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(args.sft_ckpt), trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load both parent state_dicts on CPU once
    m_sft = load_base_model(str(args.sft_ckpt), dtype)
    sd_sft = {k: v.detach().cpu() for k, v in m_sft.state_dict().items()}
    del m_sft
    gc.collect()

    m_grpo = load_base_model(str(args.grpo_ckpt), dtype)
    sd_grpo = {k: v.detach().cpu() for k, v in m_grpo.state_dict().items()}
    sd_sft, sft_src = load_parent_sources(args.sft_ckpt, sd_sft, args.fp32_parents)
    sd_grpo, grpo_src = load_parent_sources(args.grpo_ckpt, sd_grpo, args.fp32_parents)
    parent_precision = {"sft": sft_src, "grpo": grpo_src}
    print(f"Soup parents: SFT={sft_src} GRPO={grpo_src} (fp32 when {FP32_WEIGHTS_FILE} is present)", flush=True)
    # Keep m_grpo as our reusable GPU eval shell
    model = m_grpo.to(device)
    model.eval()

    results_by_alpha: dict[str, dict] = {}
    cast_by_alpha: dict[str, dict] = {}
    best_alpha: float | None = None
    best_key: tuple[float, float, float] = (-1.0, -1.0, -1.0)

    for alpha in args.alphas:
        a_str = f"a{int(round(alpha * 100)):02d}"
        tag = f"{args.tag_prefix}-{a_str}"
        print(f"\n--- Soup alpha={alpha:.2f} ({tag}) ---", flush=True)
        cast = interpolate_into(model, sd_sft, sd_grpo, alpha, dtype, stats=True)
        print(f"  bf16 cast: realised alpha={cast['realised_alpha']} norm_ratio={cast['realised_norm_ratio']} "
              f"cosine={cast['delta_cosine']} frac_delta_lost={cast['frac_delta_lost']}", flush=True)
        rep = run_benchmark_eval(
            model,
            tokenizer,
            tag=tag,
            model_id=f"Soup({args.sft_ckpt.name}, {args.grpo_ckpt.name}, alpha={alpha:.2f})",
            thinking=args.thinking,
            runs_dir=Path("/content/soup_runs"),
            results_dir=args.results_dir,
            workers=args.workers,
        )
        rep["soup_alpha"] = alpha
        rep["soup_parent_precision"] = parent_precision
        rep["soup_bf16_cast"] = cast
        cast_by_alpha[f"{alpha:.2f}"] = cast
        (args.results_dir / f"{tag}.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")

        if args.backup_dir:
            res_dst = args.backup_dir / "results"
            res_dst.mkdir(parents=True, exist_ok=True)
            for fname in (f"{tag}.json", f"{tag}_summary.md"):
                p = args.results_dir / fname
                if p.exists():
                    shutil.copy2(p, res_dst / fname)

        score_key = metric_score(rep)
        results_by_alpha[tag] = rep
        if score_key > best_key:
            best_key = score_key
            best_alpha = alpha

    assert best_alpha is not None
    p55(f"WINNING_SOUP_ALPHA={best_alpha:.2f} score_key={best_key}")

    # Re-materialize the winning alpha and save it atomically to disk + Drive
    interpolate_into(model, sd_sft, sd_grpo, best_alpha, dtype)
    meta = {
        "best_alpha": best_alpha,
        "alphas_tested": args.alphas,
        "sft_ckpt": str(args.sft_ckpt),
        "grpo_ckpt": str(args.grpo_ckpt),
        "parent_precision": parent_precision,
        "bf16_cast_by_alpha": cast_by_alpha,
        "elapsed_min": round((time.time() - t0) / 60, 2),
    }

    def _build_soup(tmp: Path) -> None:
        model.save_pretrained(tmp)
        tokenizer.save_pretrained(tmp)
        (tmp / "soup_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    atomic_write_dir(args.out_best_ckpt, _build_soup)
    print(f"Saved winning soup (alpha={best_alpha:.2f}) -> {args.out_best_ckpt}", flush=True)

    if args.backup_dir:
        ckpt_dst = args.backup_dir / "checkpoints" / args.out_best_ckpt.name
        ok, msg = safe_mirror(args.out_best_ckpt, ckpt_dst)
        print(("" if ok else "[WARN] ") + msg + ("" if ok else f"; soup kept at {args.out_best_ckpt}"), flush=True)

    # Print compact summary across ALL results in results_dir (SFT + GRPO + all Soup alphas)
    compact = {}
    p55("================ SCALE LEADERBOARD ================")
    for jp in sorted(args.results_dir.glob("*.json")):
        d = json.loads(jp.read_text(encoding="utf-8"))
        bms = d.get("benchmarks", {})
        if not bms:
            continue
        se = bms.get("swifteval", {})
        he = bms.get("humaneval_swift", {})
        tag = jp.stem
        compact[tag] = {
            "swifteval": {
                "pass_at_1": se.get("pass_at_1", 0.0),
                "pass_at_5": se.get("pass_at_5", 0.0),
                "compile_rate": se.get("compile_rate", 0.0),
                "mean_gen_tokens": se.get("mean_gen_tokens", 0.0),
                "error_buckets": se.get("error_buckets", {}),
            },
            "humaneval_swift": {
                "pass_at_1": he.get("pass_at_1", 0.0),
                "compile_rate": he.get("compile_rate", 0.0),
                "mean_gen_tokens": he.get("mean_gen_tokens", 0.0),
                "error_buckets": he.get("error_buckets", {}),
            },
        }
        p55(
            f"{tag:34s} | SE p@1={se.get('pass_at_1',0)*100:5.1f}% p@5={se.get('pass_at_5',0)*100:5.1f}% "
            f"comp={se.get('compile_rate',0)*100:5.1f}% | HE p@1={he.get('pass_at_1',0)*100:5.1f}% "
            f"comp={he.get('compile_rate',0)*100:5.1f}%"
        )

    p55("COMPACT_SCALE_JSON=" + json.dumps(compact, separators=(",", ":")))

    tar_path = args.results_dir.parent / f"{args.tag_prefix}_results.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for p in sorted(args.results_dir.glob("*")):
            if p.is_file():
                tf.add(p, arcname=p.name)
    if args.backup_dir:
        shutil.copy2(tar_path, args.backup_dir / tar_path.name)
    p55(f"SCALE_RESULTS_TAR={tar_path} ({tar_path.stat().st_size / 1024:.1f} KB)")
    p55(f"SOUP_SWEEP_DONE best_alpha={best_alpha:.2f} elapsed={(time.time() - t0)/60:.1f}m")


if __name__ == "__main__":
    main()
