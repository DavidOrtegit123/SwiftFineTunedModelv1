"""Same-basin Model Soup sweep across alpha in {0.20, 0.30, 0.35, 0.50}.

Computes exact linear weight interpolation `(1 - alpha) * SFT + alpha * GRPO`
in float32 (cast back to bf16), evaluates each alpha on SwiftEval-25 &
HumanEval-Swift using Swift 6.4.3, saves ONLY the winning soup checkpoint to
disk + Google Drive, and bundles all scored results into a compact tarball.
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
import tarfile
import time
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from scripts.colab_phase2_sft import load_base_model, run_benchmark_eval


def p55(text: str) -> None:
    pad = " " * 55
    for line in text.splitlines():
        print(f"{pad}{line}", flush=True)


def interpolate_into(model, sd_sft: dict, sd_grpo: dict, alpha: float, dtype) -> None:
    """Write `(1 - alpha) * SFT + alpha * GRPO` directly into `model` parameters in-place."""
    import torch

    with torch.no_grad():
        params_and_bufs = dict(model.named_parameters())
        params_and_bufs.update(dict(model.named_buffers()))
        for k, v_sft in sd_sft.items():
            target = params_and_bufs.get(k)
            if target is None:
                continue
            v_grpo = sd_grpo[k]
            if v_sft.is_floating_point():
                blended = ((1.0 - alpha) * v_sft.float() + alpha * v_grpo.float()).to(dtype)
                target.data.copy_(blended)
            else:
                target.data.copy_(v_sft)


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
    # Keep m_grpo as our reusable GPU eval shell
    model = m_grpo.to(device)
    model.eval()

    results_by_alpha: dict[str, dict] = {}
    best_alpha: float | None = None
    best_key: tuple[float, float, float] = (-1.0, -1.0, -1.0)

    for alpha in args.alphas:
        a_str = f"a{int(round(alpha * 100)):02d}"
        tag = f"{args.tag_prefix}-{a_str}"
        print(f"\n--- Soup alpha={alpha:.2f} ({tag}) ---", flush=True)
        interpolate_into(model, sd_sft, sd_grpo, alpha, dtype)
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

    # Re-materialize the winning alpha and save it cleanly to disk + Drive
    interpolate_into(model, sd_sft, sd_grpo, best_alpha, dtype)
    if args.out_best_ckpt.exists():
        shutil.rmtree(args.out_best_ckpt)
    args.out_best_ckpt.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out_best_ckpt)
    tokenizer.save_pretrained(args.out_best_ckpt)
    meta = {
        "best_alpha": best_alpha,
        "alphas_tested": args.alphas,
        "sft_ckpt": str(args.sft_ckpt),
        "grpo_ckpt": str(args.grpo_ckpt),
        "elapsed_min": round((time.time() - t0) / 60, 2),
    }
    (args.out_best_ckpt / "soup_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved winning soup (alpha={best_alpha:.2f}) -> {args.out_best_ckpt}", flush=True)

    if args.backup_dir:
        ckpt_dst = args.backup_dir / "checkpoints" / args.out_best_ckpt.name
        try:
            ckpt_bytes = sum(f.stat().st_size for f in args.out_best_ckpt.rglob("*") if f.is_file())
            free_bytes = shutil.disk_usage(args.backup_dir).free
            if ckpt_dst.exists():
                free_bytes += sum(f.stat().st_size for f in ckpt_dst.rglob("*") if f.is_file())
            if free_bytes < ckpt_bytes + 512 * 1024 * 1024:
                print(
                    f"[WARN] Skipping Drive soup mirror ({free_bytes / 1e9:.1f} GB free < "
                    f"{ckpt_bytes / 1e9:.1f} GB needed); soup kept at {args.out_best_ckpt}",
                    flush=True,
                )
            else:
                if ckpt_dst.exists():
                    shutil.rmtree(ckpt_dst)
                ckpt_dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(args.out_best_ckpt, ckpt_dst)
                print(f"Mirrored winning soup checkpoint -> {ckpt_dst}", flush=True)
        except OSError as e:
            print(f"[WARN] Drive soup mirror failed ({e}); soup kept at {args.out_best_ckpt}", flush=True)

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
