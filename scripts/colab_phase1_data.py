"""Phase 1: Build compiler- & unit-test-verified Swift SFT + GRPO datasets in Colab.

Data provenance (100% open permissive / distillable teacher, strictly Swift 6.4 verified):
  - Stream 1: nuprl/MultiPL-E `mbpp-swift` (396 Swift problems with unit tests) solved by
              open teacher Qwen/Qwen2.5-Coder-7B-Instruct and verified by execution.
  - Stream 2: Open HF Swift instruction pairs (Magicoder-OSS-Instruct-75K,
              OpenCoder-LLM/opc-sft-stage2) filtered by `HeldOutDedup` and Swift 6.4 `swiftc`.
  - Stream 3A: Diverse KodCode/KodCode-V1 problems translated into Swift + unit tests by
               open teacher and verified by Swift 6.4 compilation + execution.
  - Stream 3B: Idiomatic Swift curriculum (protocols, generics, String.Index, optionals,
               indirect enums, closures, @propertyWrapper, Foundation/Codable, concurrency)
               synthesized by open teacher and verified by Swift 6.4 compilation + execution.

All streams pass `data_gen.dedup.HeldOutDedup` against all 28 SwiftEval and 158 HumanEval-Swift problems.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from data_gen.dedup import HeldOutDedup
from eval.benchmarks import SYSTEM_PROMPT, assemble_humaneval_swift, extract_code
from eval.sandbox import LocalCompilePool, cleanup_job, run_binary_local, swift_version

UNIT_PASS_MARKER = "__SWIFT_UNIT_PASS__"
FLAGS_SWIFT5 = ("-swift-version", "5", "-Onone")

# Diverse idiomatic Swift curriculum seeds (topic, subtopic, difficulty, style)
# Strictly distinct from held-out SwiftEval problems; expanded via open teacher model + unit tests.
IDIOMATIC_SWIFT_SEEDS: list[tuple[str, str, str]] = [
    ("String & Unicode", "safe character indexing, slicing substrings by integer offset, and grapheme clusters", "medium"),
    ("String & Unicode", "run-length encoding and decoding of ASCII/Unicode strings with edge cases", "medium"),
    ("String & Unicode", "camelCase, snake_case, and kebab-case identifier converter handling acronyms", "medium"),
    ("String & Unicode", "CSV line parser supporting quoted fields and escaped double quotes", "hard"),
    ("String & Unicode", "semantic version (SemVer) parser and Comparable struct with prerelease ordering", "medium"),
    ("String & Unicode", "URL query string parser and encoder handling percent-encoding and duplicate keys", "medium"),
    ("String & Unicode", "Markdown inline bold/italic/code span tokenizer returning an enum token array", "hard"),
    ("String & Unicode", "INI configuration file parser returning nested [String: [String: String]] with error handling", "medium"),
    ("String & Unicode", "glob wildcard pattern matcher supporting * and ? without regex", "medium"),
    ("String & Unicode", "template string interpolator replacing {{key}} placeholders from a dictionary with missing-key error", "medium"),
    ("String & Unicode", "Roman numeral bidirectional converter with validation errors for malformed input", "medium"),
    ("String & Unicode", "balanced bracket validator supporting (), [], {}, and string literals", "medium"),
    ("String & Unicode", "word wrap formatter breaking text cleanly at a maximum column width", "medium"),
    ("String & Unicode", "longest common prefix and suffix utilities on string arrays", "easy"),
    ("String & Unicode", "base32 or hex encoder/decoder operating on Data and String", "medium"),
    ("Generics & Collections", "generic fixed-capacity RingBuffer<Element> struct with enqueue, dequeue, peek, and isFull", "medium"),
    ("Generics & Collections", "generic binary MinHeap<Element: Comparable> with push, pop, peek, and heapify", "medium"),
    ("Generics & Collections", "generic Trie (prefix tree) supporting insert, contains, startsWith, and wordsWithPrefix", "medium"),
    ("Generics & Collections", "generic DisjointSet (Union-Find) with path compression and union by rank for Hashable elements", "medium"),
    ("Generics & Collections", "generic BiMap<Left: Hashable, Right: Hashable> maintaining one-to-one bidirectional lookup", "medium"),
    ("Generics & Collections", "generic Multiset (Bag<Element: Hashable>) with insert, remove, count, and union/intersection", "medium"),
    ("Generics & Collections", "generic Deque<Element> double-ended queue with amortized O(1) push/pop front and back", "medium"),
    ("Generics & Collections", "generic SparseMatrix<T: Equatable> with default zero value and subscript(row, col)", "medium"),
    ("Generics & Collections", "generic OrderedDictionary<Key: Hashable, Value> preserving insertion order with subscript access", "hard"),
    ("Generics & Collections", "generic IntervalSet merging overlapping ClosedRange<Int> intervals and querying membership", "hard"),
    ("Generics & Collections", "generic Graph<Vertex: Hashable> with adjacency list, BFS shortest path, and cycle detection", "hard"),
    ("Generics & Collections", "generic PriorityQueue<Element> with custom comparator closure", "medium"),
    ("Generics & Collections", "generic SlidingWindow<Element> computing rolling aggregates over a fixed window size", "medium"),
    ("Generics & Collections", "generic BloomFilter-like or FixedCapacitySet with custom hash combiner", "medium"),
    ("Generics & Collections", "generic Matrix<T: Numeric> with transpose, multiplication, and dimension validation", "hard"),
    ("Protocols & Associated Types", "custom Sequence and IteratorProtocol generating Fibonacci or Collatz sequences lazily", "medium"),
    ("Protocols & Associated Types", "protocol Validator with associatedtype Input and composite AllOf/AnyOf validators", "medium"),
    ("Protocols & Associated Types", "protocol Reducer with associatedtype State and Action implementing a pure unidirectional Store", "medium"),
    ("Protocols & Associated Types", "protocol KeyValueStore with associatedtype Key: Hashable and Value plus InMemoryStore and PrefixedStore", "medium"),
    ("Protocols & Associated Types", "protocol Codec with associatedtype Encoded and Decoded plus chained composition", "medium"),
    ("Protocols & Associated Types", "protocol Diffable computing insertions and removals between two arrays of Identifiable items", "medium"),
    ("Protocols & Associated Types", "protocol MetricCollector recording counters and gauges with snapshot summary", "medium"),
    ("Protocols & Associated Types", "protocol TaskScheduler with priority-ordered execution queue and cancellation by ID", "hard"),
    ("Protocols & Associated Types", "protocol Specification pattern with and/or/not combinators filtering generic items", "medium"),
    ("Protocols & Associated Types", "protocol EventBus with typed subscriptions and broadcast dispatch", "medium"),
    ("Protocols & Associated Types", "protocol Paginator slicing an array into page metadata (items, pageIndex, hasNext, totalPages)", "easy"),
    ("Protocols & Associated Types", "protocol Tokenizer with associatedtype Token parsing arithmetic or boolean expressions", "medium"),
    ("Indirect Enums & Trees", "indirect enum BoolExpr (literal, not, and, or) with evaluate(env:) and simplify()", "medium"),
    ("Indirect Enums & Trees", "indirect enum BinaryTree<T: Comparable> with insert, contains, height, and inorder traversal", "medium"),
    ("Indirect Enums & Trees", "indirect enum LinkedList<T> with prepend, map, filter, reverse, and toArray", "medium"),
    ("Indirect Enums & Trees", "indirect enum JSONValue (null, bool, number, string, array, object) with pretty-printing and keypath lookup", "hard"),
    ("Indirect Enums & Trees", "indirect enum RegexAST (empty, char, concat, alt, star) matching strings via backtracking", "hard"),
    ("Indirect Enums & Trees", "indirect enum OrgNode (employee, department) calculating headcount, budget, and max depth", "medium"),
    ("Indirect Enums & Trees", "indirect enum MathExpr (constant, variable, add, mul, pow) with symbolic differentiation", "hard"),
    ("Indirect Enums & Trees", "indirect enum RoseTree<T> (multi-way tree) with map, flatten, and BFS level-order traversal", "medium"),
    ("Optionals & Error Handling", "Result-based validation pipeline accumulating all validation errors (Validated<T, E>) instead of failing fast", "medium"),
    ("Optionals & Error Handling", "safe nested dictionary keypath getter/setter supporting dot-separated paths and typed extraction", "medium"),
    ("Optionals & Error Handling", "bank account ledger struct with typed LedgerError (insufficientFunds, invalidAmount, frozenAccount) and transaction history", "medium"),
    ("Optionals & Error Handling", "type-safe command-line argument parser supporting --flag, --key=value, positional args, and ParseError", "hard"),
    ("Optionals & Error Handling", "circuit breaker state struct (closed, open, halfOpen) tracking consecutive failures and cooldown", "hard"),
    ("Optionals & Error Handling", "safe array extension methods (safe subscript, chunked(into:), windowed(size:), uniqued())", "easy"),
    ("Closures & Functional", "function composition, currying, partial application, and pipe/apply generic helper functions", "easy"),
    ("Closures & Functional", "lazy Thunk<T> / BoxedLazy class evaluating an expensive closure once and caching the result", "easy"),
    ("Closures & Functional", "generic UndoRedoManager<State> recording snapshots with undo(), redo(), and maxHistory limit", "medium"),
    ("Closures & Functional", "generic Middleware chain executing (Context, next) closures in order with short-circuiting", "medium"),
    ("Closures & Functional", "batch accumulator collecting items and flushing via callback when batch size is reached", "medium"),
    ("Closures & Functional", "generic groupBy, partition, zipLongest, and scan (prefix-reduce) higher-order sequence functions", "easy"),
    ("Property Wrappers", "@propertyWrapper Trimmed trimming leading/trailing whitespace on String assignment", "easy"),
    ("Property Wrappers", "@propertyWrapper Normalized converting assigned strings to lowercase and collapsing internal spaces", "easy"),
    ("Property Wrappers", "@propertyWrapper History<Value> storing every assigned value with projectedValue exposing past values", "medium"),
    ("Property Wrappers", "@propertyWrapper NonEmpty<T: Collection> rejecting empty assignments by keeping the previous valid value", "medium"),
    ("Property Wrappers", "@propertyWrapper Bounded<T: Comparable> wrapping around modulo-style or clamping with hit-bound counter", "medium"),
    ("Property Wrappers", "@propertyWrapper DefaultEmptyArray / Coalesced<T> returning a fallback value when nil is assigned", "easy"),
    ("Foundation & Codable", "Codable struct with custom init(from:) decoding flexible types (Int or numeric String) and ISO-8601 dates", "medium"),
    ("Foundation & Codable", "Codable enum with associated values serialized as tagged JSON {type, payload}", "hard"),
    ("Foundation & Codable", "Foundation Data binary reader/writer for big-endian UInt16/UInt32 and length-prefixed UTF-8 strings", "hard"),
    ("Foundation & Codable", "in-memory token bucket or sliding-window statistics tracker using TimeInterval timestamps passed explicitly", "medium"),
    ("Foundation & Codable", "UUID-keyed in-memory repository supporting CRUD, predicate queries, and Codable JSON export/import", "medium"),
    ("Concurrency & Thread Safety", "thread-safe generic AtomicBox<T> class using NSLock with get, set, and atomic mutate(_:)", "medium"),
    ("Concurrency & Thread Safety", "thread-safe generic ConcurrentDictionary<Key: Hashable, Value> using DispatchQueue barrier", "medium"),
    ("Concurrency & Thread Safety", "thread-safe generic BoundedQueue<T> using NSLock tested with DispatchQueue.concurrentPerform", "medium"),
    ("Concurrency & Thread Safety", "thread-safe ID generator / sequence counter using NSLock verified under concurrentPerform", "easy"),
    ("Algorithms in Swift", "Dijkstra shortest path on weighted directed graph returning (distance, path)", "hard"),
    ("Algorithms in Swift", "Kahn's topological sort detecting cycles and returning nil on cyclic graphs", "medium"),
    ("Algorithms in Swift", "Levenshtein edit distance and longest common subsequence (LCS) on Swift Strings", "medium"),
    ("Algorithms in Swift", "KMP substring search returning all start indices in a Swift String", "hard"),
    ("Algorithms in Swift", "merge intervals, insert interval, and find minimum meeting rooms", "medium"),
    ("Algorithms in Swift", "monotonic stack problems: next greater element and largest rectangle in histogram", "medium"),
    ("Algorithms in Swift", "0/1 knapsack and coin change dynamic programming functions", "medium"),
    ("Algorithms in Swift", "binary search variants: lowerBound, upperBound, and search in rotated sorted array", "medium"),
    ("Algorithms in Swift", "expression evaluator for Reverse Polish Notation (RPN) and Shunting-Yard infix-to-RPN", "hard"),
    ("Algorithms in Swift", "Sudoku board validator and N-Queens solution counter", "medium"),
    ("Algorithms in Swift", "spiral matrix traversal and in-place 90-degree matrix rotation", "medium"),
    ("Algorithms in Swift", "LRU-free LFU (Least Frequently Used) key-value cache with O(1) or clean eviction", "hard"),
    ("Algorithms in Swift", "consistent hashing ring mapping keys to virtual server nodes", "hard"),
    ("Algorithms in Swift", "Huffman coding tree builder generating prefix-free bit codes for characters", "hard"),
    ("Algorithms in Swift", "date/calendar arithmetic helper: leap year, days in month, day of week, and adding days", "medium"),
]


def hf_rows_fetch(dataset: str, config: str, split: str, max_rows: int = 1000, offset: int = 0) -> list[dict]:
    """Fetch rows from Hugging Face datasets-server REST API without `datasets` library."""
    rows: list[dict] = []
    cur = offset
    while len(rows) < max_rows:
        length = min(100, max_rows - len(rows))
        url = (
            "https://datasets-server.huggingface.co/rows?"
            + urllib.parse.urlencode({
                "dataset": dataset,
                "config": config,
                "split": split,
                "offset": cur,
                "length": length,
            })
        )
        req = urllib.request.Request(url, headers={"User-Agent": "SwiftFineTunedModelv1/1.0"})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                break
            except Exception as e:
                if attempt == 2:
                    print(f"[WARN] HF fetch stopped for {dataset}/{config} at offset {cur}: {e}", flush=True)
                    return rows
                time.sleep(2 * (attempt + 1))
        batch = payload.get("rows", [])
        if not batch:
            break
        for item in batch:
            rows.append(item["row"])
        cur += len(batch)
        if cur >= int(payload.get("num_rows_total", 0)):
            break
    return rows


def ensure_swift_on_path() -> None:
    swiftly_bin = Path.home() / ".local/share/swiftly/bin"
    if (swiftly_bin / "swift").exists() and str(swiftly_bin) not in os.environ.get("PATH", ""):
        os.environ["PATH"] = f"{swiftly_bin}:{os.environ['PATH']}"
    if not shutil.which("swiftc"):
        raise RuntimeError("swiftc not found on PATH! Run Phase 0 or install swiftly first.")


def load_teacher(model_id: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    bf16_ok = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16_ok else torch.float16
    print(f"\nLoading teacher model {model_id} (dtype={dtype})...", flush=True)
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=dtype, attn_implementation="sdpa", device_map="auto", trust_remote_code=True
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=dtype, attn_implementation="sdpa", device_map="auto", trust_remote_code=True
        )
    model.eval()
    print(f"Loaded teacher in {time.time() - t0:.1f}s", flush=True)
    return model, tokenizer


def batched_generate(
    model,
    tokenizer,
    prompts: list[tuple[str, str]],
    *,
    batch_size: int = 16,
    max_new_tokens: int = 1024,
    temperature: float = 0.4,
    top_p: float = 0.95,
    seed: int = 42,
    label: str = "gen",
) -> list[str]:
    import torch

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    rendered = []
    for sys_p, usr_p in prompts:
        msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}]
        try:
            s = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            s = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        rendered.append(s)

    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if temperature > 0:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p

    outputs: list[str] = []
    t0 = time.time()
    for start in range(0, len(rendered), batch_size):
        batch = rendered[start : start + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True).to(model.device)
        in_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            out_ids = model.generate(**enc, **gen_kwargs)
        for i in range(len(batch)):
            txt = tokenizer.decode(out_ids[i][in_len:], skip_special_tokens=True)
            outputs.append(txt.strip())
        done = min(start + batch_size, len(rendered))
        if (start // batch_size) % 3 == 0 or done >= len(rendered):
            print(f"  [{label}] {done}/{len(rendered)} ({time.time() - t0:.1f}s)", flush=True)
    return outputs


def verify_compile_only(pool: LocalCompilePool, code: str) -> bool:
    src = code if "import Foundation" in code else f"import Foundation\n\n{code}\n"
    c = pool.compile(src, flags=("-swift-version", "5", "-typecheck"))
    cleanup_job(c.job_dir)
    return c.ok


def verify_compile_and_run(pool: LocalCompilePool, source: str, marker: str = UNIT_PASS_MARKER) -> tuple[bool, str]:
    c = pool.compile(source, flags=FLAGS_SWIFT5)
    try:
        if not c.ok:
            return False, "compile_error"
        res = run_binary_local(c.job_dir, run_timeout_s=5)
        if res.status == "ok" and marker in res.stdout:
            return True, "pass"
        return False, res.status
    finally:
        cleanup_job(c.job_dir)


# ---------------------------------------------------------------------------
# Stream 1: nuprl/MultiPL-E `mbpp-swift` solved by teacher + unit-test verified
# ---------------------------------------------------------------------------
def build_stream1_mbpp_swift(
    model,
    tokenizer,
    pool: LocalCompilePool,
    dedup: HeldOutDedup,
    *,
    n_samples: int = 4,
    batch_size: int = 16,
) -> tuple[list[dict], list[dict], dict]:
    print("\n=== Stream 1: nuprl/MultiPL-E mbpp-swift ===", flush=True)
    raw_rows = hf_rows_fetch("nuprl/MultiPL-E", "mbpp-swift", "test", max_rows=500)
    print(f"Fetched {len(raw_rows)} mbpp-swift problems", flush=True)

    clean_probs = []
    dedup_drops = 0
    for idx, r in enumerate(raw_rows):
        prob = {
            "id": idx,
            "name": r.get("name", f"mbpp_swift_{idx}"),
            "prompt": r["prompt"],
            "tests": r["tests"],
        }
        contaminated, _ = dedup.check(prob["prompt"])
        if contaminated:
            dedup_drops += 1
            continue
        clean_probs.append(prob)
    print(f"After HeldOutDedup: {len(clean_probs)} clean ({dedup_drops} dropped)", flush=True)

    user_templates = [
        (
            "Complete the following Swift function.\n\n"
            "```swift\n{prompt}\n```\n\n"
            "Return only the complete Swift implementation (including the full function "
            "declaration and any needed imports or helpers) in a single ```swift code block. "
            "Do not include tests, assert statements, or example usage."
        ),
        (
            "Implement this Swift function according to its doc comment and signature:\n\n"
            "```swift\n{prompt}\n```\n\n"
            "Provide only the complete Swift code inside one ```swift fenced block."
        ),
    ]

    jobs: list[tuple[dict, int, str]] = []
    for i, prob in enumerate(clean_probs):
        usr = user_templates[i % len(user_templates)].replace("{prompt}", prob["prompt"].strip())
        for k in range(n_samples):
            jobs.append((prob, k, usr))

    replies = batched_generate(
        model,
        tokenizer,
        [(SYSTEM_PROMPT, usr) for _, _, usr in jobs],
        batch_size=batch_size,
        max_new_tokens=768,
        temperature=0.4,
        seed=101,
        label="mbpp-swift",
    )

    def _eval(item: tuple[dict, int, str, str]):
        prob, k, usr, reply = item
        code = extract_code(reply)
        if not code.strip():
            return prob, usr, code, False
        src = assemble_humaneval_swift(prob, code)
        ok, _ = verify_compile_and_run(pool, src, marker="__SWIFTBENCH_PASS__")
        return prob, usr, code, ok

    with ThreadPoolExecutor(max_workers=pool.n) as ex:
        results = list(ex.map(_eval, [(p, k, u, r) for (p, k, u), r in zip(jobs, replies)]))

    best_by_name: dict[str, tuple[dict, str, str]] = {}
    for prob, usr, code, ok in results:
        if not ok:
            continue
        contam, _ = dedup.check(usr, code)
        if contam:
            continue
        name = prob["name"]
        if name not in best_by_name or len(code) < len(best_by_name[name][2]):
            best_by_name[name] = (prob, usr, code)

    sft_rows = []
    rl_rows = []
    for prob in clean_probs:
        usr = user_templates[0].replace("{prompt}", prob["prompt"].strip())
        rl_rows.append({
            "id": f"mbpp_swift:{prob['name']}",
            "source": "mbpp_swift",
            "kind": "multipl_e",
            "system": SYSTEM_PROMPT,
            "user": usr,
            "problem": prob,
        })
        if prob["name"] in best_by_name:
            _, chosen_usr, code = best_by_name[prob["name"]]
            sft_rows.append({
                "source": "mbpp_swift_verified",
                "category": "algorithms",
                "system": SYSTEM_PROMPT,
                "user": chosen_usr,
                "assistant": f"```swift\n{code.strip()}\n```",
                "verified": "compile_and_test",
            })

    stats = {
        "fetched": len(raw_rows),
        "dedup_dropped": dedup_drops,
        "clean_problems": len(clean_probs),
        "solved_verified": len(sft_rows),
        "rl_problems": len(rl_rows),
    }
    print(f"Stream 1 done: {stats}", flush=True)
    return sft_rows, rl_rows, stats


# ---------------------------------------------------------------------------
# Stream 2: Public HF Swift instructions filtered through Swift 6.4 swiftc
# ---------------------------------------------------------------------------
SWIFT_HINT_RE = re.compile(r"```swift\b|\bswift\b", re.I)


def build_stream2_public_swift(
    pool: LocalCompilePool,
    dedup: HeldOutDedup,
    max_keep: int = 800,
) -> tuple[list[dict], dict]:
    print("\n=== Stream 2: Public Open HF Swift Instructions (swiftc-verified) ===", flush=True)
    candidates: list[tuple[str, str, str]] = []  # (source, user, assistant)

    # 2a. OpenCoder-LLM/opc-sft-stage2 (mceval_instruct + evol_instruct)
    try:
        from huggingface_hub import hf_hub_download, list_repo_files
        import pyarrow.parquet as pq

        for repo_id, subset_prefix, u_col, a_col, src_tag in [
            ("OpenCoder-LLM/opc-sft-stage2", "mceval_instruct", "instruction", "output", "opc_mceval_swift"),
            ("OpenCoder-LLM/opc-sft-stage2", "evol_instruct", "instruction", "output", "opc_evol_swift"),
            ("ise-uiuc/Magicoder-OSS-Instruct-75K", "", "problem", "solution", "magicoder_oss_swift"),
        ]:
            try:
                files = list_repo_files(repo_id, repo_type="dataset")
                data_files = [
                    f for f in files
                    if (f.endswith(".parquet") or f.endswith(".jsonl"))
                    and (not subset_prefix or subset_prefix in f)
                ]
                print(f"  Scanning {repo_id} ({subset_prefix or 'all'}): {len(data_files)} files", flush=True)
                for df in data_files[:4]:
                    local_f = hf_hub_download(repo_id=repo_id, filename=df, repo_type="dataset")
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
                            is_swift = (str(lg).lower() == "swift") or ("```swift" in a.lower())
                            if is_swift:
                                candidates.append((src_tag, str(u).strip(), str(a).strip()))
                    else:
                        with open(local_f, "r", encoding="utf-8") as fh:
                            for line in fh:
                                if not line.strip():
                                    continue
                                r = json.loads(line)
                                u = str(r.get(u_col, "")).strip()
                                a = str(r.get(a_col, "")).strip()
                                lg = str(r.get("lang", "")).lower()
                                if u and a and (lg == "swift" or "```swift" in a.lower()):
                                    candidates.append((src_tag, u, a))
            except Exception as e:
                print(f"  [WARN] Skipped {repo_id}/{subset_prefix}: {e}", flush=True)
    except Exception as e:
        print(f"  [WARN] Public HF scan error: {e}", flush=True)

    print(f"  Found {len(candidates)} raw Swift instruction candidates", flush=True)
    random.Random(42).shuffle(candidates)

    filtered = []
    dedup_drops = 0
    seen_prompts: set[str] = set()
    for src_tag, u, a in candidates:
        if len(u) < 20 or len(u) > 2500 or len(a) > 4500:
            continue
        key = u[:200].lower()
        if key in seen_prompts:
            continue
        seen_prompts.add(key)
        code = extract_code(a)
        if len(code.splitlines()) < 3 or any(
            apple in code for apple in ("import SwiftUI", "import UIKit", "import AppKit", "import Combine", "import CoreData")
        ):
            continue
        contam, _ = dedup.check(u, code)
        if contam:
            dedup_drops += 1
            continue
        filtered.append((src_tag, u, a, code))
        if len(filtered) >= max_keep * 3:
            break

    def _check(item: tuple[str, str, str, str]):
        src_tag, u, a, code = item
        ok = verify_compile_only(pool, code)
        return src_tag, u, a, code, ok

    with ThreadPoolExecutor(max_workers=pool.n) as ex:
        checked = list(ex.map(_check, filtered))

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
        "after_filter": len(filtered),
        "dedup_dropped": dedup_drops,
        "swiftc_verified": len(sft_rows),
    }
    print(f"Stream 2 done: {stats}", flush=True)
    return sft_rows, stats


# ---------------------------------------------------------------------------
# Stream 3A & 3B: Teacher-synthesized + Swift 6.4 unit-test-verified tasks
# ---------------------------------------------------------------------------
SECTION_CTX_RE = re.compile(r"===CONTEXT===\s*(.*?)\s*===SOLUTION===", re.S)
SECTION_PROMPT_TO_CTX_RE = re.compile(r"===PROMPT===\s*(.*?)\s*(?:===CONTEXT===|===SOLUTION===)", re.S)
SECTION_SOL_RE = re.compile(r"===SOLUTION===\s*(.*?)\s*===TESTS===", re.S)
SECTION_TESTS_RE = re.compile(r"===TESTS===\s*(.*)", re.S)


def parse_synthesized_task(text: str) -> tuple[str, str, str, str] | None:
    m_p = SECTION_PROMPT_TO_CTX_RE.search(text)
    m_s = SECTION_SOL_RE.search(text)
    m_t = SECTION_TESTS_RE.search(text)
    if not (m_p and m_s and m_t):
        return None
    prompt = m_p.group(1).strip()
    m_c = SECTION_CTX_RE.search(text)
    raw_ctx = m_c.group(1).strip() if m_c else ""
    context = "" if raw_ctx.upper() in ("", "NONE", "N/A") else extract_code(raw_ctx)
    solution = extract_code(m_s.group(1).strip())
    tests = extract_code(m_t.group(1).strip())
    if len(prompt) < 30 or len(solution.splitlines()) < 3 or tests.count("assert(") < 3:
        return None
    return prompt, context, solution, tests


def assemble_unit_test_swift(solution: str, tests: str, context: str = "", *, marker: str = UNIT_PASS_MARKER) -> str:
    parts = []
    combined = f"{context}\n{solution}\n{tests}"
    if "import Foundation" not in combined:
        parts.append("import Foundation")
    if context.strip():
        parts.append(context.strip())
    parts.append(solution)
    parts.append(tests)
    parts.append(f'print("\\n{marker}")')
    return "\n\n".join(parts) + "\n"


def build_stream3_synthesized(
    model,
    tokenizer,
    pool: LocalCompilePool,
    dedup: HeldOutDedup,
    *,
    kodcode_n: int = 500,
    idiomatic_rounds: int = 3,
    batch_size: int = 16,
) -> tuple[list[dict], list[dict], dict]:
    print("\n=== Stream 3A: KodCode-V1 -> Swift + Unit Tests (MultiPL-T style) ===", flush=True)
    kod_rows = hf_rows_fetch("KodCode/KodCode-V1", "default", "train", max_rows=kodcode_n * 2)
    kod_prompts: list[tuple[str, str]] = []
    kod_dedup_drops = 0

    synth_sys = (
        "You are an expert Swift 6 programmer creating clean, self-contained Swift programming "
        "tasks with verified solutions and unit tests. Never use UIKit, SwiftUI, AppKit, Combine, "
        "or XCTest — use standard Swift and Foundation on Linux with `assert(...)` statements."
    )

    for r in kod_rows:
        if len(kod_prompts) >= kodcode_n:
            break
        q = str(r.get("question", "")).strip()
        if not q or len(q) > 1500:
            continue
        if r.get("style") == "Online Judge":
            continue
        sim = r.get("benchmark_similarity")
        if isinstance(sim, (int, float)) and sim >= 0.65:
            continue
        contam, _ = dedup.check(q)
        if contam:
            kod_dedup_drops += 1
            continue
        usr = (
            "Translate the following coding problem into an idiomatic, self-contained Swift task, "
            "implementation, and unit tests (using Swift `assert(...)`, not XCTest).\n\n"
            f"Source problem:\n{q}\n\n"
            "Output EXACTLY these three sections with no extra text:\n"
            "===PROMPT===\n"
            "(Clear Swift task description including the exact Swift function/type declaration to implement, "
            "ending with: Return only the complete Swift implementation in a single ```swift code block.)\n"
            "===SOLUTION===\n"
            "```swift\n(complete compilable Swift implementation)\n```\n"
            "===TESTS===\n"
            "```swift\n(at least 4 independent `assert(...)` checks testing normal and edge cases)\n```"
        )
        kod_prompts.append((synth_sys, usr))

    print(f"Queued {len(kod_prompts)} KodCode-V1 translation jobs ({kod_dedup_drops} dedup-dropped)", flush=True)
    kod_replies = batched_generate(
        model, tokenizer, kod_prompts,
        batch_size=batch_size, max_new_tokens=1100, temperature=0.5, seed=202, label="kodcode-swift"
    )

    print("\n=== Stream 3B: Idiomatic Swift Curriculum Synthesis + Unit Tests ===", flush=True)
    idio_jobs: list[tuple[str, str, str]] = []  # (category, sys, usr)
    variations = [
        "Include a clean protocol or supporting type declaration that the implementation must use/conform to.",
        "Focus on clean Swift idioms (value semantics, safe String/Optional handling, edge cases, and generics).",
        "Make it a practical self-contained Swift component with realistic edge cases and error handling.",
    ]
    for r_idx in range(idiomatic_rounds):
        for cat, topic, diff in IDIOMATIC_SWIFT_SEEDS:
            use_ctx = (r_idx == 0)
            if use_ctx:
                usr = (
                    f"Create a self-contained {diff}-difficulty Swift programming task in category '{cat}' about: {topic}.\n"
                    "Define a clean protocol or supporting enum/error type in ===CONTEXT=== that already exists, "
                    "and implement the conforming class/struct/extension in ===SOLUTION=== WITHOUT redeclaring anything from ===CONTEXT===.\n\n"
                    "Output EXACTLY these four sections with no extra text:\n"
                    "===PROMPT===\n"
                    "(Clear Swift task description and exact declaration to implement. End with: "
                    "Return only the complete Swift implementation in a single ```swift code block. Do not include tests or a main function.)\n"
                    "===CONTEXT===\n"
                    "```swift\n(pre-existing protocol/enum/error declarations)\n```\n"
                    "===SOLUTION===\n"
                    "```swift\n(complete Swift implementation using ===CONTEXT=== without repeating it)\n```\n"
                    "===TESTS===\n"
                    "```swift\n(at least 5 `assert(...)` checks verifying normal behavior and edge cases)\n```"
                )
            else:
                usr = (
                    f"Create a self-contained {diff}-difficulty Swift programming task in category '{cat}' about: {topic}.\n"
                    f"{variations[r_idx % len(variations)]}\n"
                    f"Variation #{r_idx + 1}: make the API design and scenario distinct and concrete.\n\n"
                    "Output EXACTLY these three sections with no extra text:\n"
                    "===PROMPT===\n"
                    "(Clear Swift task description including the exact declaration to implement. End with: "
                    "Return only the complete Swift implementation in a single ```swift code block. Do not include tests or a main function.)\n"
                    "===SOLUTION===\n"
                    "```swift\n(complete self-contained Swift implementation compiling on Linux Swift 6 with Foundation)\n```\n"
                    "===TESTS===\n"
                    "```swift\n(at least 5 `assert(...)` checks verifying normal behavior and edge cases; do not redeclare solution types)\n```"
                )
            idio_jobs.append((cat, synth_sys, usr))

    print(f"Queued {len(idio_jobs)} idiomatic Swift synthesis jobs", flush=True)
    idio_replies = batched_generate(
        model, tokenizer, [(s, u) for _, s, u in idio_jobs],
        batch_size=batch_size, max_new_tokens=1200, temperature=0.7, seed=303, label="idiomatic-swift"
    )

    all_parsed: list[tuple[str, str, str, str, str, str]] = []  # (source, cat, prompt, ctx, sol, tests)
    for rep in kod_replies:
        parsed = parse_synthesized_task(rep)
        if parsed:
            all_parsed.append(("kodcode_swift", "algorithms", *parsed))
    for (cat, _, _), rep in zip(idio_jobs, idio_replies):
        parsed = parse_synthesized_task(rep)
        if parsed:
            all_parsed.append(("idiomatic_swift", cat, *parsed))

    print(f"Parsed {len(all_parsed)} structured tasks; verifying with HeldOutDedup + Swift 6.4...", flush=True)

    dedup_ok = []
    synth_dedup_drops = 0
    seen = set()
    for src, cat, pr, ctx, sol, ts in all_parsed:
        full_user = (
            f"{pr}\n\nThese declarations already exist. Use them but do not repeat them:\n```swift\n{ctx}\n```"
            if ctx and ctx not in pr
            else pr
        )
        key = full_user[:160].lower()
        if key in seen:
            continue
        seen.add(key)
        contam, _ = dedup.check(full_user, sol)
        if contam:
            synth_dedup_drops += 1
            continue
        if any(bad in f"{ctx}\n{sol}\n{ts}" for bad in ("import SwiftUI", "import UIKit", "import AppKit", "XCTest")):
            continue
        dedup_ok.append((src, cat, full_user, ctx, sol, ts))

    def _verify(item: tuple[str, str, str, str, str, str]):
        src, cat, pr, ctx, sol, ts = item
        full_swift = assemble_unit_test_swift(sol, ts, context=ctx)
        ok, status = verify_compile_and_run(pool, full_swift, marker=UNIT_PASS_MARKER)
        return src, cat, pr, ctx, sol, ts, ok, status

    with ThreadPoolExecutor(max_workers=pool.n) as ex:
        verified = list(ex.map(_verify, dedup_ok))

    sft_rows = []
    rl_rows = []
    status_counts = Counter()
    by_source = Counter()
    for idx, (src, cat, pr, ctx, sol, ts, ok, status) in enumerate(verified):
        status_counts[status] += 1
        if not ok:
            continue
        by_source[src] += 1
        sft_rows.append({
            "source": src,
            "category": cat,
            "system": SYSTEM_PROMPT,
            "user": pr,
            "assistant": f"```swift\n{sol.strip()}\n```",
            "verified": "compile_and_test",
        })
        rl_rows.append({
            "id": f"{src}:{idx}",
            "source": src,
            "kind": "unit_assert",
            "system": SYSTEM_PROMPT,
            "user": pr,
            "context": ctx,
            "tests": ts,
            "pass_marker": UNIT_PASS_MARKER,
        })

    stats = {
        "kodcode_attempted": len(kod_prompts),
        "idiomatic_attempted": len(idio_jobs),
        "parsed": len(all_parsed),
        "synth_dedup_dropped": synth_dedup_drops,
        "verified_pass": len(sft_rows),
        "by_source": dict(by_source),
        "verify_statuses": dict(status_counts),
    }
    print(f"Stream 3 done: {stats}", flush=True)
    return sft_rows, rl_rows, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--out-dir", type=Path, default=Path("/content/swift_data"))
    ap.add_argument("--workers", type=int, default=min(8, max(2, os.cpu_count() or 4)))
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--mbpp-samples", type=int, default=2)
    ap.add_argument("--kodcode-n", type=int, default=350)
    ap.add_argument("--idiomatic-rounds", type=int, default=2)
    ap.add_argument("--public-max", type=int, default=800)
    args = ap.parse_args()

    t0 = time.time()
    ensure_swift_on_path()
    print("Swift toolchain:", swift_version(backend="colab"), flush=True)

    dedup = HeldOutDedup()
    print(f"Loaded HeldOutDedup: {len(dedup.held_out_texts)} held-out tasks, {len(dedup.blocked_ids)} blocked IDs", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model, tokenizer = load_teacher(args.teacher)

    try:
        with LocalCompilePool(workers=args.workers) as pool:
            s1_sft, s1_rl, s1_stats = build_stream1_mbpp_swift(
                model, tokenizer, pool, dedup, n_samples=args.mbpp_samples, batch_size=args.batch_size
            )
            s3_sft, s3_rl, s3_stats = build_stream3_synthesized(
                model, tokenizer, pool, dedup,
                kodcode_n=args.kodcode_n,
                idiomatic_rounds=args.idiomatic_rounds,
                batch_size=args.batch_size,
            )
            # Free GPU before Stream 2 CPU-only swiftc scan
            del model
            gc.collect()
            import torch
            torch.cuda.empty_cache()

            s2_sft, s2_stats = build_stream2_public_swift(pool, dedup, max_keep=args.public_max)
    finally:
        gc.collect()

    all_sft = s1_sft + s3_sft + s2_sft
    all_rl = s1_rl + s3_rl
    rng = random.Random(42)
    rng.shuffle(all_sft)
    rng.shuffle(all_rl)

    val_n = max(50, int(0.05 * len(all_sft))) if len(all_sft) > 100 else max(1, len(all_sft) // 10)
    val_sft = all_sft[:val_n]
    train_sft = all_sft[val_n:]

    def write_jsonl(path: Path, rows: list[dict]) -> None:
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    write_jsonl(args.out_dir / "sft_train.jsonl", train_sft)
    write_jsonl(args.out_dir / "sft_val.jsonl", val_sft)
    write_jsonl(args.out_dir / "rl_problems.jsonl", all_rl)

    report = {
        "teacher": args.teacher,
        "elapsed_min": round((time.time() - t0) / 60, 2),
        "sft_total": len(all_sft),
        "sft_train": len(train_sft),
        "sft_val": len(val_sft),
        "rl_problems": len(all_rl),
        "sft_by_source": dict(Counter(r["source"] for r in all_sft)),
        "sft_by_category": dict(Counter(r["category"] for r in all_sft)),
        "streams": {
            "stream1_mbpp_swift": s1_stats,
            "stream2_public_swift": s2_stats,
            "stream3_synthesized": s3_stats,
        },
    }
    (args.out_dir / "data_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n================ PHASE 1 DATA REPORT ================", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    print("PHASE1_DATA_DONE", flush=True)


if __name__ == "__main__":
    main()
