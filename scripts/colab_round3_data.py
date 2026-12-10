"""Round 3 Hybrid 80/20 Swift Dataset Builder for Colab A100/L4.

Combines:
  1. ~80% FREE Hugging Face open coding corpora (OpenCoder-LLM opc-sft-stage1/2,
     Magicoder-OSS-Instruct-75K, Magicoder-Evol-Instruct-110K, Evol-Instruct-Code-80k),
     deduplicated via `HeldOutDedup` and verified by parallel Swift 6.4 `swiftc -typecheck`,
     PLUS deterministic `swiftc`-verified context splitting (`extract_context_split`),
     PLUS `nuprl/MultiPL-E` `mbpp-swift` solved by open teacher (`Qwen2.5-Coder-7B-Instruct`).
  2. ~20% DeepSeek targeted unit-test-verified gold tasks (`r3_deepseek_sft.jsonl` +
     `r3_deepseek_rl.jsonl`, generated off-peak and verified in Docker Swift 6.4).

Produces `/content/swift_data_v3/{sft_train,sft_val,rl_problems}.jsonl` and optionally
mirrors all files to Google Drive (`--backup-dir`).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import shutil
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from data_gen.dedup import HeldOutDedup
from eval.benchmarks import SYSTEM_PROMPT, extract_code
from eval.sandbox import LocalCompilePool, swift_version
from scripts.augment_context_splits import extract_context_split
from scripts.colab_phase1_data import (
    build_stream1_mbpp_swift,
    ensure_swift_on_path,
    load_teacher,
    verify_compile_only,
)
from scripts.colab_round2_data import format_context_prompt

APPLE_ONLY_IMPORTS = (
    "import SwiftUI",
    "import UIKit",
    "import AppKit",
    "import Combine",
    "import CoreData",
    "import CoreGraphics",
    "import XCTest",
    "import Metal",
)

# Public permissive HF coding corpora containing Swift instruction pairs
PUBLIC_HF_SOURCES = [
    ("OpenCoder-LLM/opc-sft-stage2", "mceval_instruct", "instruction", "output", "opc_mceval_swift", 20),
    ("OpenCoder-LLM/opc-sft-stage2", "evol_instruct", "instruction", "output", "opc_evol_swift", 20),
    ("OpenCoder-LLM/opc-sft-stage2", "educational_instruct", "instruction", "output", "opc_edu_swift", 20),
    ("ise-uiuc/Magicoder-OSS-Instruct-75K", "", "problem", "solution", "magicoder_oss_swift", 20),
    ("ise-uiuc/Magicoder-Evol-Instruct-110K", "", "instruction", "response", "magicoder_evol_swift", 20),
    ("nickrosh/Evol-Instruct-Code-80k-v1", "", "instruction", "output", "evol_code80k_swift", 20),
    ("OpenCoder-LLM/opc-sft-stage1", "realuser_instruct", "instruction", "output", "opc1_realuser_swift", 12),
    ("OpenCoder-LLM/opc-sft-stage1", "filtered_infinity_instruct", "instruction", "output", "opc1_inf_swift", 12),
]


def mine_free_hf_swift(
    pool: LocalCompilePool,
    dedup: HeldOutDedup,
    *,
    max_keep: int = 5000,
) -> tuple[list[dict], dict]:
    """Mine free HF datasets for Swift rows, dedup against held-out, verify via swiftc."""
    from huggingface_hub import hf_hub_download, list_repo_files
    import pyarrow.parquet as pq

    print(f"\n=== Mining Free HF Swift Corpora (target up to {max_keep} swiftc-verified) ===", flush=True)
    candidates: list[tuple[str, str, str]] = []
    source_raw = Counter()

    for repo_id, subset_prefix, u_col, a_col, src_tag, max_files in PUBLIC_HF_SOURCES:
        try:
            files = list_repo_files(repo_id, repo_type="dataset")
            data_files = [
                f for f in files
                if (f.endswith(".parquet") or f.endswith(".jsonl") or f.endswith(".json"))
                and (not subset_prefix or subset_prefix in f)
                and "README" not in f
            ]
            if not data_files:
                continue
            print(f"  Scanning {repo_id} ({subset_prefix or 'all'}): {min(len(data_files), max_files)}/{len(data_files)} files", flush=True)
            for df in data_files[:max_files]:
                try:
                    local_f = hf_hub_download(repo_id=repo_id, filename=df, repo_type="dataset")
                except Exception as e:
                    print(f"    [WARN] download failed {df}: {e}", flush=True)
                    continue
                if df.endswith(".parquet"):
                    tbl = pq.read_table(local_f)
                    cols = set(tbl.column_names)
                    if u_col not in cols or a_col not in cols:
                        continue
                    us = tbl[u_col].to_pylist()
                    as_ = tbl[a_col].to_pylist()
                    langs = tbl["lang"].to_pylist() if "lang" in cols else [None] * len(us)
                    for u, a, lg in zip(us, as_, langs):
                        if not u or not a:
                            continue
                        a_s = str(a)
                        is_swift = (str(lg).lower() == "swift") or ("```swift" in a_s.lower())
                        if is_swift:
                            candidates.append((src_tag, str(u).strip(), a_s.strip()))
                            source_raw[src_tag] += 1
                elif df.endswith(".jsonl"):
                    with open(local_f, "r", encoding="utf-8", errors="ignore") as fh:
                        for line in fh:
                            if not line.strip():
                                continue
                            try:
                                r = json.loads(line)
                            except Exception:
                                continue
                            u = str(r.get(u_col, "")).strip()
                            a = str(r.get(a_col, "")).strip()
                            lg = str(r.get("lang", "")).lower()
                            if u and a and (lg == "swift" or "```swift" in a.lower()):
                                candidates.append((src_tag, u, a))
                                source_raw[src_tag] += 1
                elif df.endswith(".json"):
                    try:
                        arr = json.loads(Path(local_f).read_text(encoding="utf-8", errors="ignore"))
                    except Exception:
                        continue
                    if isinstance(arr, list):
                        for r in arr:
                            if not isinstance(r, dict):
                                continue
                            u = str(r.get(u_col, "")).strip()
                            a = str(r.get(a_col, "")).strip()
                            if u and a and "```swift" in a.lower():
                                candidates.append((src_tag, u, a))
                                source_raw[src_tag] += 1
        except Exception as e:
            print(f"  [WARN] Skipped {repo_id}/{subset_prefix}: {e}", flush=True)

    print(f"  Total raw Swift candidates: {len(candidates)} | by source: {dict(source_raw)}", flush=True)
    random.Random(42).shuffle(candidates)

    filtered = []
    dedup_drops = 0
    seen_prompts: set[str] = set()
    for src_tag, u, a in candidates:
        if len(u) < 20 or len(u) > 2600 or len(a) > 4800:
            continue
        key = " ".join(u[:200].lower().split())
        if key in seen_prompts:
            continue
        seen_prompts.add(key)
        code = extract_code(a)
        if len(code.splitlines()) < 3 or any(bad in code for bad in APPLE_ONLY_IMPORTS):
            continue
        contam, _ = dedup.check(u, code)
        if contam:
            dedup_drops += 1
            continue
        filtered.append((src_tag, u, a, code))
        if len(filtered) >= max_keep * 3:
            break

    print(f"  Typechecking {len(filtered)} clean HF candidates on {pool.n} swiftc workers...", flush=True)

    def _chk(item):
        src_tag, u, a, code = item
        ok = verify_compile_only(pool, code)
        return src_tag, u, a, code, ok

    t_c = time.time()
    with ThreadPoolExecutor(max_workers=pool.n) as ex:
        checked = list(ex.map(_chk, filtered))

    sft_rows = []
    for src_tag, u, a, code, ok in checked:
        if not ok:
            continue
        sft_rows.append({
            "source": src_tag,
            "category": "general_swift",
            "system": SYSTEM_PROMPT,
            "user": u,
            "assistant": a,
            "verified": "swiftc_typecheck",
        })
        if len(sft_rows) >= max_keep:
            break

    stats = {
        "raw_candidates": len(candidates),
        "raw_by_source": dict(source_raw),
        "after_filter": len(filtered),
        "dedup_dropped": dedup_drops,
        "swiftc_verified": len(sft_rows),
        "verified_by_source": dict(Counter(r["source"] for r in sft_rows)),
        "typecheck_sec": round(time.time() - t_c, 1),
    }
    print(f"  HF mining done: {stats}", flush=True)
    return sft_rows, stats


def build_auto_context_splits(
    pool: LocalCompilePool,
    dedup: HeldOutDedup,
    rows: list[dict],
) -> list[dict]:
    """Deterministically split multi-type HF Swift rows into context-given SFT tasks."""
    candidates = []
    seen = set()
    for r in rows:
        code = extract_code(r["assistant"])
        split = extract_context_split(r["user"], code)
        if not split:
            continue
        task, ctx, entry, sol = split
        key = (entry + "::" + ctx[:80]).lower()
        if key in seen:
            continue
        seen.add(key)
        prompt = format_context_prompt(task, ctx, entry)
        contam, _ = dedup.check(prompt, f"{ctx}\n{sol}")
        if contam:
            continue
        candidates.append((r.get("category", "general_swift"), prompt, ctx, sol))

    print(f"  Verifying {len(candidates)} deterministic context splits via swiftc...", flush=True)

    def _chk(item):
        cat, prompt, ctx, sol = item
        ok = verify_compile_only(pool, f"import Foundation\n\n{ctx}\n\n{sol}\n")
        return item, ok

    verified = []
    with ThreadPoolExecutor(max_workers=pool.n) as ex:
        for (cat, prompt, ctx, sol), ok in ex.map(_chk, candidates):
            if ok:
                verified.append({
                    "source": "auto_context_split",
                    "category": cat,
                    "system": SYSTEM_PROMPT,
                    "user": prompt,
                    "assistant": f"```swift\n{sol}\n```",
                    "verified": "swiftc_context_split_no_redecl",
                })
    print(f"  Verified {len(verified)}/{len(candidates)} deterministic context splits!", flush=True)
    return verified


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deepseek-dir", type=Path, required=True, help="Dir containing r3_deepseek_sft.jsonl and r3_deepseek_rl.jsonl")
    ap.add_argument("--out-dir", type=Path, default=Path("/content/swift_data_v3"))
    ap.add_argument("--backup-dir", type=Path, default=None, help="Optional Google Drive dir to mirror outputs.")
    ap.add_argument("--max-hf-keep", type=int, default=5000)
    ap.add_argument("--mbpp-teacher", default="Qwen/Qwen2.5-Coder-7B-Instruct", help="Open teacher for mbpp-swift (or 'none' to skip SFT solve).")
    ap.add_argument("--mbpp-samples", type=int, default=4)
    ap.add_argument("--mbpp-batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=min(12, max(4, os.cpu_count() or 4)))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    ensure_swift_on_path()
    print("Swift toolchain:", swift_version(backend="colab"), flush=True)
    dedup = HeldOutDedup()

    # 1. Load DeepSeek 20% targeted gold slice (defense-in-depth HeldOutDedup re-check)
    ds_sft_path = args.deepseek_dir / "r3_deepseek_sft.jsonl"
    ds_rl_path = args.deepseek_dir / "r3_deepseek_rl.jsonl"
    assert ds_sft_path.exists() and ds_rl_path.exists(), f"Missing DeepSeek files in {args.deepseek_dir}"

    ds_sft_raw = [json.loads(l) for l in open(ds_sft_path, encoding="utf-8") if l.strip()]
    ds_rl_raw = [json.loads(l) for l in open(ds_rl_path, encoding="utf-8") if l.strip()]
    ds_sft = [r for r in ds_sft_raw if not dedup.check(r["user"], r["assistant"])[0]]
    ds_rl = [r for r in ds_rl_raw if not dedup.check(r["user"], r.get("context", ""))[0]]
    print(f"Loaded DeepSeek gold: {len(ds_sft)} SFT, {len(ds_rl)} RL (post-dedup)", flush=True)

    with LocalCompilePool(workers=args.workers) as pool:
        # 2. Mine 80% free HF Swift corpora + deterministic context splits
        hf_sft, hf_stats = mine_free_hf_swift(pool, dedup, max_keep=args.max_hf_keep)
        split_sft = build_auto_context_splits(pool, dedup, hf_sft)

        # 3. Free nuprl/MultiPL-E mbpp-swift RL + verified teacher solutions
        mbpp_sft: list[dict] = []
        mbpp_rl: list[dict] = []
        mbpp_stats: dict = {}
        if args.mbpp_teacher.lower() != "none":
            model, tok = load_teacher(args.mbpp_teacher)
            try:
                mbpp_sft, mbpp_rl, mbpp_stats = build_stream1_mbpp_swift(
                    model, tok, pool, dedup, n_samples=args.mbpp_samples, batch_size=args.mbpp_batch
                )
            finally:
                del model, tok
                gc.collect()
                import torch
                torch.cuda.empty_cache()

    # 4. Stratified train / val split (keep 5% of each stream in val, zero prompt leakage!)
    rng = random.Random(args.seed)

    def _split(rows: list[dict], frac: float = 0.05) -> tuple[list[dict], list[dict]]:
        arr = list(rows)
        rng.shuffle(arr)
        n_val = max(1, int(len(arr) * frac)) if len(arr) >= 20 else 0
        return arr[n_val:], arr[:n_val]

    hf_tr, hf_va = _split(hf_sft)
    sp_tr, sp_va = _split(split_sft)
    mb_tr, mb_va = _split(mbpp_sft)
    ds_ctx = [r for r in ds_sft if r["source"] == "r3_deepseek_context_unit"]
    ds_alg = [r for r in ds_sft if r["source"] != "r3_deepseek_context_unit"]
    dc_tr, dc_va = _split(ds_ctx)
    da_tr, da_va = _split(ds_alg)

    # Balanced SFT v3 mix:
    # - 1x general free HF (~4k-5k)
    # - 2x deterministic context splits + 2x DeepSeek context_unit (strong no-redeclaration + protocol signal!)
    # - 1x DeepSeek algo_unit + 2x mbpp-swift (matches HumanEval-Swift doc-comment style!)
    sft_train = list(hf_tr) + list(da_tr) + list(sp_tr) * 2 + list(dc_tr) * 2 + list(mb_tr) * 2
    sft_val = hf_va + sp_va + mb_va + dc_va + da_va
    rng.shuffle(sft_train)
    rng.shuffle(sft_val)

    rl_all = list(ds_rl) + list(mbpp_rl)
    rng.shuffle(rl_all)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    def _write_jsonl(path: Path, rows: list[dict]) -> None:
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    _write_jsonl(args.out_dir / "sft_train.jsonl", sft_train)
    _write_jsonl(args.out_dir / "sft_val.jsonl", sft_val)
    _write_jsonl(args.out_dir / "rl_problems.jsonl", rl_all)

    n_rl_ctx = sum(1 for r in rl_all if r.get("context", "").strip())
    report = {
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "sft_train_rows": len(sft_train),
        "sft_val_rows": len(sft_val),
        "rl_problems_total": len(rl_all),
        "rl_context_count": n_rl_ctx,
        "rl_algo_count": len(rl_all) - n_rl_ctx,
        "rl_context_share": round(n_rl_ctx / max(1, len(rl_all)), 3),
        "train_by_source": dict(Counter(r["source"] for r in sft_train)),
        "rl_by_source": dict(Counter(r["source"] for r in rl_all)),
        "hf_stats": hf_stats,
        "auto_context_splits_unique": len(split_sft),
        "mbpp_stats": mbpp_stats,
    }
    (args.out_dir / "round3_data_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    if args.backup_dir:
        args.backup_dir.mkdir(parents=True, exist_ok=True)
        for name in ("sft_train.jsonl", "sft_val.jsonl", "rl_problems.jsonl", "round3_data_report.json"):
            shutil.copy2(args.out_dir / name, args.backup_dir / name)
        print(f"Backed up swift_data_v3 to {args.backup_dir}", flush=True)

    print("\n================ ROUND 3 DATA REPORT ================", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    print("ROUND3_DATA_DONE", flush=True)


if __name__ == "__main__":
    main()
