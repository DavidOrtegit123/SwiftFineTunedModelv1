"""Round 2 Data Engine: Context-aware (no-redeclaration) Swift tasks + 2-stage unit-test synthesis.

Directly targets the #1 SwiftEval-25 failure mode observed in Phase 0 & Phase 2 SFT v1:
`redeclaration` (37% of SwiftEval samples) + `protocol_conformance` + `cannot_find_in_scope`
+ `string_index` + `type_mismatch`, while strictly obeying `HeldOutDedup` (zero held-out overlap)
and open-teacher / Swift 6.4.3 compiler-verified provenance.

Produces `/content/swift_data_v2/{sft_train,sft_val,rl_problems}.jsonl` merging Phase 1 verified data
with Round 2 verified context-split tasks, 2-stage idiomatic Swift tasks, and self-repaired mbpp-swift.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import re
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
from eval.benchmarks import PASS_MARKER, SYSTEM_PROMPT, assemble_humaneval_swift, extract_code
from eval.sandbox import LocalCompilePool, cleanup_job, run_binary_local, swift_version
from scripts.colab_phase1_data import (
    IDIOMATIC_SWIFT_SEEDS,
    UNIT_PASS_MARKER,
    assemble_unit_test_swift,
    batched_generate,
    ensure_swift_on_path,
    load_teacher,
    verify_compile_and_run,
    verify_compile_only,
)

FLAGS_SWIFT5 = ("-swift-version", "5", "-Onone")

CTX_BLOCK_RE = re.compile(r"===CONTEXT===\s*(.*?)\s*===ENTRYPOINT===", re.S)
TASK_BLOCK_RE = re.compile(r"===TASK===\s*(.*?)\s*===CONTEXT===", re.S)
ENTRY_BLOCK_RE = re.compile(r"===ENTRYPOINT===\s*(.*?)\s*===SOLUTION===", re.S)
SOL_ONLY_RE = re.compile(r"===SOLUTION===\s*(.*)", re.S)
DECL_NAME_RE = re.compile(
    r"^\s*(?:public\s+|internal\s+|private\s+|indirect\s+|final\s+|open\s+)?"
    r"(protocol|enum|struct|class|typealias|actor)\s+([A-Za-z_]\w*)",
    re.M,
)


def extract_top_level_decls(code: str) -> set[tuple[str, str]]:
    """Return set of (kind, name) for top-level type/protocol declarations."""
    return {(m.group(1), m.group(2)) for m in DECL_NAME_RE.finditer(code)}


def has_redeclaration(context: str, solution: str) -> bool:
    """True if solution redeclares any protocol/enum/struct/class/typealias already in context."""
    ctx_names = {name for _, name in extract_top_level_decls(context)}
    sol_names = {name for _, name in extract_top_level_decls(solution)}
    return bool(ctx_names & sol_names)


def format_context_prompt(task: str, context: str, entrypoint: str) -> str:
    ctx_block = (
        f"These declarations already exist. Use them but do not repeat them:\n"
        f"```swift\n{context.strip()}\n```\n\n"
        if context.strip()
        else ""
    )
    return (
        f"Write Swift code for the following task.\n\n"
        f"Task: {task.strip()}\n\n"
        f"{ctx_block}"
        f"Implement this declaration:\n"
        f"```swift\n{entrypoint.strip()}\n```\n\n"
        "Return only the complete Swift implementation in a single ```swift code block. "
        "Do not include tests, example usage, or a main function."
    )


def parse_stage1_design(text: str) -> tuple[str, str, str, str] | None:
    mt = TASK_BLOCK_RE.search(text)
    mc = CTX_BLOCK_RE.search(text)
    me = ENTRY_BLOCK_RE.search(text)
    ms = SOL_ONLY_RE.search(text)
    if not (mt and mc and me and ms):
        return None
    task = mt.group(1).strip()
    raw_ctx = mc.group(1).strip()
    context = "" if raw_ctx.upper() in ("", "NONE", "N/A") else extract_code(raw_ctx)
    entrypoint = extract_code(me.group(1).strip())
    solution = extract_code(ms.group(1).strip())
    if len(task) < 20 or len(entrypoint) < 6 or len(solution.splitlines()) < 3:
        return None
    if context and has_redeclaration(context, solution):
        return None
    return task, context, entrypoint, solution


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--phase1-dir", type=Path, default=Path("/content/swift_data"))
    ap.add_argument("--out-dir", type=Path, default=Path("/content/swift_data_v2"))
    ap.add_argument("--workers", type=int, default=min(8, max(2, os.cpu_count() or 4)))
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=2)
    args = ap.parse_args()

    t0 = time.time()
    ensure_swift_on_path()
    print("Swift toolchain:", swift_version(backend="colab"), flush=True)
    dedup = HeldOutDedup()

    # Load existing Phase 1 verified datasets
    p1_train = [json.loads(l) for l in open(args.phase1_dir / "sft_train.jsonl", encoding="utf-8") if l.strip()]
    p1_val = [json.loads(l) for l in open(args.phase1_dir / "sft_val.jsonl", encoding="utf-8") if l.strip()]
    p1_rl = [json.loads(l) for l in open(args.phase1_dir / "rl_problems.jsonl", encoding="utf-8") if l.strip()]
    print(f"Loaded Phase 1: {len(p1_train)} train, {len(p1_val)} val, {len(p1_rl)} RL", flush=True)

    # Identify unsolved mbpp-swift problems for 1-round teacher repair
    solved_mbpp_prompts = {r["user"] for r in (p1_train + p1_val) if r["source"] == "mbpp_swift_verified"}
    unsolved_mbpp = [r for r in p1_rl if r["source"] == "mbpp_swift" and r["user"] not in solved_mbpp_prompts]
    print(f"Found {len(unsolved_mbpp)} unsolved mbpp-swift RL problems for teacher retry", flush=True)

    model, tokenizer = load_teacher(args.teacher)

    new_sft: list[dict] = []
    new_rl: list[dict] = []
    stats: dict = {}

    try:
        with LocalCompilePool(workers=args.workers) as pool:
            # --- Part A: Two-stage Protocol/Context Idiomatic Swift Synthesis ---
            print("\n=== Round 2A: 2-Stage Context-Aware Swift Synthesis ===", flush=True)
            sys_p = (
                "You are an expert Swift 6 programmer designing clean, self-contained Swift tasks "
                "for Linux Foundation (never UIKit, SwiftUI, AppKit, Combine, or XCTest)."
            )
            stage1_jobs: list[tuple[str, str, str]] = []
            styles = [
                "Put a protocol and/or custom Error enum in ===CONTEXT===, and implement the conforming class/struct/extension in ===SOLUTION=== WITHOUT redeclaring anything from ===CONTEXT===.",
                "Put supporting enum/struct/typealias types in ===CONTEXT===, and implement a generic class/struct/func in ===SOLUTION=== WITHOUT redeclaring anything from ===CONTEXT===.",
            ]
            for r_idx in range(args.rounds):
                for cat, topic, diff in IDIOMATIC_SWIFT_SEEDS:
                    usr = (
                        f"Design a {diff}-difficulty Swift programming task in category '{cat}' about: {topic}.\n"
                        f"{styles[r_idx % len(styles)]}\n"
                        f"Variant #{r_idx + 1}: make the names and API concrete and distinct.\n\n"
                        "Output EXACTLY these four sections (no tests, no extra prose):\n"
                        "===TASK===\n"
                        "(1-3 concise sentences describing what to implement)\n"
                        "===CONTEXT===\n"
                        "```swift\n(pre-existing protocol, enum, struct, or error declarations)\n```\n"
                        "===ENTRYPOINT===\n"
                        "```swift\n(just the single declaration header line, e.g. `class Foo<T>: BarProtocol` or `func solve(_ s: String) throws -> Int`)\n```\n"
                        "===SOLUTION===\n"
                        "```swift\n(complete Swift implementation that uses ===CONTEXT=== WITHOUT repeating any declaration from ===CONTEXT===)\n```"
                    )
                    stage1_jobs.append((cat, sys_p, usr))

            s1_replies = batched_generate(
                model, tokenizer, [(s, u) for _, s, u in stage1_jobs],
                batch_size=args.batch_size, max_new_tokens=900, temperature=0.65, seed=404, label="r2-stage1"
            )

            compiled_designs: list[tuple[str, str, str, str, str]] = []  # (cat, task, ctx, entry, sol)
            s1_parsed = 0
            s1_dedup_drop = 0
            seen_tasks = set()

            candidates = []
            for (cat, _, _), rep in zip(stage1_jobs, s1_replies):
                parsed = parse_stage1_design(rep)
                if not parsed:
                    continue
                s1_parsed += 1
                task, ctx, entry, sol = parsed
                if any(bad in f"{ctx}\n{sol}" for bad in ("SwiftUI", "UIKit", "AppKit", "XCTest", "Combine")):
                    continue
                full_prompt = format_context_prompt(task, ctx, entry)
                key = (task[:100] + entry[:60]).lower()
                if key in seen_tasks:
                    continue
                seen_tasks.add(key)
                contam, _ = dedup.check(full_prompt, f"{ctx}\n{sol}")
                if contam:
                    s1_dedup_drop += 1
                    continue
                candidates.append((cat, task, ctx, entry, sol))

            def _compile_design(item):
                cat, task, ctx, entry, sol = item
                src = f"import Foundation\n\n{ctx}\n\n{sol}\n"
                ok = verify_compile_only(pool, src)
                return item, ok

            with ThreadPoolExecutor(max_workers=pool.n) as ex:
                for item, ok in ex.map(_compile_design, candidates):
                    if ok:
                        compiled_designs.append(item)

            print(
                f"Stage 1 compiled: {len(compiled_designs)}/{len(candidates)} "
                f"(parsed={s1_parsed}/{len(stage1_jobs)}, dedup_drop={s1_dedup_drop})",
                flush=True,
            )

            # --- Stage 2: Write unit tests for EVERY compiling design and verify by execution ---
            print("\n=== Round 2B: Unit-Test Generation & Execution Verification ===", flush=True)
            test_jobs = []
            for cat, task, ctx, entry, sol in compiled_designs:
                usr = (
                    "Write 4–6 clean Swift `assert(...)` unit tests (NOT XCTest) to verify the Swift implementation below.\n"
                    "Do NOT redeclare any types or functions already shown; only write top-level test code.\n\n"
                    f"Existing context:\n```swift\n{ctx}\n```\n\n"
                    f"Implementation:\n```swift\n{sol}\n```\n\n"
                    "Return ONLY the test assertions in a single ```swift code block."
                )
                test_jobs.append((sys_p, usr))

            test_replies = batched_generate(
                model, tokenizer, test_jobs,
                batch_size=args.batch_size, max_new_tokens=512, temperature=0.3, seed=505, label="r2-tests"
            )

            def _verify_test(pair):
                (cat, task, ctx, entry, sol), trep = pair
                tests = extract_code(trep)
                if tests.count("assert(") < 3 or "XCTest" in tests:
                    return (cat, task, ctx, entry, sol, tests, False, "bad_tests")
                full_swift = assemble_unit_test_swift(sol, tests, context=ctx)
                ok, st = verify_compile_and_run(pool, full_swift, marker=UNIT_PASS_MARKER)
                return (cat, task, ctx, entry, sol, tests, ok, st)

            with ThreadPoolExecutor(max_workers=pool.n) as ex:
                verified_r2 = list(ex.map(_verify_test, zip(compiled_designs, test_replies)))

            r2_statuses = Counter()
            r2_sft_compile_only = 0
            r2_sft_unit_pass = 0
            for idx, (cat, task, ctx, entry, sol, tests, ok, st) in enumerate(verified_r2):
                r2_statuses[st] += 1
                user_prompt = format_context_prompt(task, ctx, entry)
                if ok:
                    r2_sft_unit_pass += 1
                    new_sft.append({
                        "source": "r2_context_unit_verified",
                        "category": cat,
                        "system": SYSTEM_PROMPT,
                        "user": user_prompt,
                        "assistant": f"```swift\n{sol.strip()}\n```",
                        "verified": "compile_and_test",
                    })
                    new_rl.append({
                        "id": f"r2_ctx:{idx}",
                        "source": "r2_context_unit_verified",
                        "kind": "unit_assert",
                        "system": SYSTEM_PROMPT,
                        "user": user_prompt,
                        "context": ctx,
                        "tests": tests,
                        "pass_marker": UNIT_PASS_MARKER,
                    })
                else:
                    # Still a 100% swiftc-compiled, non-redeclaring context-following SFT example!
                    r2_sft_compile_only += 1
                    new_sft.append({
                        "source": "r2_context_swiftc_verified",
                        "category": cat,
                        "system": SYSTEM_PROMPT,
                        "user": user_prompt,
                        "assistant": f"```swift\n{sol.strip()}\n```",
                        "verified": "swiftc_typecheck_no_redecl",
                    })

            stats["round2_context"] = {
                "attempted": len(stage1_jobs),
                "compiled_designs": len(compiled_designs),
                "unit_test_passed": r2_sft_unit_pass,
                "compile_only_no_redecl": r2_sft_compile_only,
                "test_statuses": dict(r2_statuses),
            }
            print("Round 2A/B stats:", stats["round2_context"], flush=True)

            # --- Part C: Retry unsolved mbpp-swift with n=4 diverse samples ---
            print("\n=== Round 2C: Recovering Harder Unsolved mbpp-swift Problems ===", flush=True)
            retry_jobs = []
            for item in unsolved_mbpp:
                for k in range(4):
                    retry_jobs.append((item, k))

            retry_replies = batched_generate(
                model, tokenizer,
                [(SYSTEM_PROMPT, item["user"]) for item, _ in retry_jobs],
                batch_size=args.batch_size, max_new_tokens=768, temperature=0.6, seed=606, label="r2-mbpp-retry"
            )

            def _eval_retry(pair):
                (item, k), rep = pair
                code = extract_code(rep)
                if not code.strip():
                    return item, code, False
                src = assemble_humaneval_swift(item["problem"], code)
                ok, _ = verify_compile_and_run(pool, src, marker=PASS_MARKER)
                return item, code, ok

            with ThreadPoolExecutor(max_workers=pool.n) as ex:
                retry_res = list(ex.map(_eval_retry, zip(retry_jobs, retry_replies)))

            best_retry: dict[str, tuple[dict, str]] = {}
            for item, code, ok in retry_res:
                if not ok:
                    continue
                contam, _ = dedup.check(item["user"], code)
                if contam:
                    continue
                pid = item["id"]
                if pid not in best_retry or len(code) < len(best_retry[pid][1]):
                    best_retry[pid] = (item, code)

            for pid, (item, code) in best_retry.items():
                new_sft.append({
                    "source": "mbpp_swift_retry_verified",
                    "category": "algorithms",
                    "system": SYSTEM_PROMPT,
                    "user": item["user"],
                    "assistant": f"```swift\n{code.strip()}\n```",
                    "verified": "compile_and_test",
                })
            stats["mbpp_retry"] = {"attempted": len(unsolved_mbpp), "recovered": len(best_retry)}
            print("Round 2C stats:", stats["mbpp_retry"], flush=True)
    finally:
        del model
        gc.collect()
        import torch
        torch.cuda.empty_cache()

    # Merge Phase 1 + Round 2 (upsample unit-tested & context-no-redeclaration pairs 2x in train for strong signal!)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    rng.shuffle(new_sft)
    n_new_val = max(10, int(0.05 * len(new_sft))) if len(new_sft) >= 40 else 0
    val_all = p1_val + new_sft[:n_new_val]
    train_base = p1_train + new_sft[n_new_val:]

    # Light 2x weighting of unit-test-verified & context-no-redeclaration pairs vs general_swift
    train_all = list(train_base)
    for r in train_base:
        if r["source"] in (
            "mbpp_swift_verified",
            "mbpp_swift_retry_verified",
            "kodcode_swift",
            "idiomatic_swift",
            "r2_context_unit_verified",
            "r2_context_swiftc_verified",
        ):
            train_all.append(r)
    rng.shuffle(train_all)

    rl_all = p1_rl + new_rl
    rng.shuffle(rl_all)

    def write_jsonl(path: Path, rows: list[dict]) -> None:
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    write_jsonl(args.out_dir / "sft_train.jsonl", train_all)
    write_jsonl(args.out_dir / "sft_val.jsonl", val_all)
    write_jsonl(args.out_dir / "rl_problems.jsonl", rl_all)

    report = {
        "elapsed_min": round((time.time() - t0) / 60, 2),
        "sft_train_rows": len(train_all),
        "sft_val_rows": len(val_all),
        "rl_problems_total": len(rl_all),
        "new_sft_added": len(new_sft),
        "new_rl_added": len(new_rl),
        "train_by_source": dict(Counter(r["source"] for r in train_all)),
        "details": stats,
    }
    (args.out_dir / "round2_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n================ ROUND 2 DATA REPORT ================", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    print("ROUND2_DATA_DONE", flush=True)


if __name__ == "__main__":
    main()
