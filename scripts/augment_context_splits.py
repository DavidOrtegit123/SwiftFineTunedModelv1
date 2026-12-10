"""Deterministically split verified multi-declaration Swift files into context-aware SFT pairs.

Scans already-deduped, Swift-6.4-verified SFT files in `/content/swift_data_v2/sft_train.jsonl`,
extracts top-level `protocol` / `enum` / `typealias` declarations as pre-existing context,
keeps the conforming/using `class` / `struct` / `extension` / `func` as the target solution
WITHOUT repeating context, and verifies every split with `swiftc -swift-version 5 -typecheck`
and `HeldOutDedup`.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from data_gen.dedup import HeldOutDedup
from eval.benchmarks import SYSTEM_PROMPT, extract_code
from eval.sandbox import LocalCompilePool
from scripts.colab_phase1_data import ensure_swift_on_path, verify_compile_only
from scripts.colab_round2_data import format_context_prompt, has_redeclaration

TOP_DECL_RE = re.compile(
    r"^(?:@\w+(?:\([^)]*\))?\s*)*(?:public\s+|internal\s+|private\s+|indirect\s+|final\s+|open\s+)?"
    r"(protocol|enum|typealias|struct|class|extension|func|actor)\s+([A-Za-z_]\w*)"
)


def split_top_level_blocks(code: str) -> list[tuple[str, str, str]]:
    """Split Swift source into top-level (kind, name, text) blocks using brace-depth tracking."""
    blocks: list[tuple[str, str, str]] = []
    lines = code.splitlines()
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()
        if not stripped or stripped.startswith("//") or stripped.startswith("import "):
            i += 1
            continue
        m = TOP_DECL_RE.match(stripped)
        if not m:
            i += 1
            continue
        kind, name = m.group(1), m.group(2)
        start = i
        if kind == "typealias":
            blocks.append((kind, name, line))
            i += 1
            continue
        depth = 0
        opened = False
        while i < n:
            cur = lines[i]
            # Strip line comments naively for brace counting
            code_part = cur.split("//", 1)[0]
            depth += code_part.count("{") - code_part.count("}")
            if "{" in code_part:
                opened = True
            i += 1
            if opened and depth <= 0:
                break
        if opened and depth == 0:
            blocks.append((kind, name, "\n".join(lines[start:i])))
    return blocks


def extract_context_split(user_prompt: str, code: str) -> tuple[str, str, str, str] | None:
    """Return (task_summary, context, entrypoint, solution) if clean context split exists."""
    blocks = split_top_level_blocks(code)
    if len(blocks) < 2:
        return None
    ctx_blocks = [b for b in blocks if b[0] in ("protocol", "enum", "typealias")]
    sol_blocks = [b for b in blocks if b[0] in ("class", "struct", "extension", "func", "actor")]
    if not ctx_blocks or not sol_blocks:
        return None

    context = "\n\n".join(b[2] for b in ctx_blocks).strip()
    solution = "\n\n".join(b[2] for b in sol_blocks).strip()
    if has_redeclaration(context, solution):
        return None

    # Require solution to actually reference at least one context symbol
    ctx_names = [b[1] for b in ctx_blocks]
    if not any(re.search(rf"\b{re.escape(nm)}\b", solution) for nm in ctx_names):
        return None

    # Entrypoint is the header line of the first solution block (up to `{`)
    first_sol_line = sol_blocks[0][2].splitlines()[0].strip()
    entrypoint = first_sol_line.split("{", 1)[0].strip()
    if len(entrypoint) < 6:
        return None

    # Concise task description from original user prompt (first 2 sentences / 400 chars)
    task = " ".join(user_prompt.strip().split())[:400]
    return task, context, entrypoint, solution


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("/content/swift_data_v2"))
    ap.add_argument("--workers", type=int, default=min(8, max(2, os.cpu_count() or 4)))
    ap.add_argument("--repeat", type=int, default=2, help="Weighting copies of each verified split in train.")
    args = ap.parse_args()

    ensure_swift_on_path()
    dedup = HeldOutDedup()

    train_path = args.data_dir / "sft_train.jsonl"
    rows = [json.loads(l) for l in open(train_path, encoding="utf-8") if l.strip()]

    candidates = []
    seen = set()
    for r in rows:
        if r.get("source", "").startswith("r2_context") or r.get("source") == "auto_context_split":
            continue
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

    print(f"Found {len(candidates)} candidate deterministic context splits; verifying with swiftc...", flush=True)
    verified_rows = []
    with LocalCompilePool(workers=args.workers) as pool:
        def _chk(item):
            cat, prompt, ctx, sol = item
            ok = verify_compile_only(pool, f"import Foundation\n\n{ctx}\n\n{sol}\n")
            return item, ok

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for (cat, prompt, ctx, sol), ok in ex.map(_chk, candidates):
                if ok:
                    verified_rows.append({
                        "source": "auto_context_split",
                        "category": cat,
                        "system": SYSTEM_PROMPT,
                        "user": prompt,
                        "assistant": f"```swift\n{sol}\n```",
                        "verified": "swiftc_context_split_no_redecl",
                    })

    print(f"Verified {len(verified_rows)}/{len(candidates)} deterministic context-split SFT pairs!", flush=True)
    augmented = list(rows)
    for _ in range(args.repeat):
        augmented.extend(verified_rows)
    random.Random(42).shuffle(augmented)

    with open(train_path, "w", encoding="utf-8") as f:
        for r in augmented:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Updated {train_path}: {len(rows)} -> {len(augmented)} train rows (+{len(verified_rows) * args.repeat})", flush=True)
    print("AUGMENT_CONTEXT_SPLITS_DONE", flush=True)


if __name__ == "__main__":
    main()
