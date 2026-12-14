"""Round 4 §2 Targeted Swift Data Generator via DeepSeek API + Docker Swift 6.4 Sandbox.

Extends the Round 3 pipeline with Round 4 experimental controls (`docs/ROUND4.md` §2):
  - Separate Round 4 output paths (`data/synth/round4/`), preserving all v3 artifacts untouched.
  - Strict off-peak UTC gate, worst-case in-flight USD budget reservation, and persistent
    cross-restart budget tracking (`r4_budget_state.json`), hard-capped at `$5` unless overridden.
  - Fail-closed deduplication against ALL THREE public eval files (`HeldOutDedup`), prior v3
    SFT/RL corpora (`CorpusDedupIndex`), and already-accepted Round 4 tasks.
  - Three targeted curriculum buckets matching Round 4 §2:
      1. `ctx_decl_protocols_codable` (50% budget, `context_unit`): Existing declarations,
         scope, protocols, generics, associated types, Foundation, and Codable (`deepseek-v4-pro`
         for medium/hard, `deepseek-flash` for easy).
      2. `ctx_idioms_concurrency` (25% budget, `context_unit`): Optionals, typed errors,
         value semantics, Unicode/String.Index, collections, closures, and deterministic
         concurrency (`deepseek-v4-pro` for hard, `deepseek-flash` for easy/medium).
      3. `algo_boundaries` (15% budget, `algo_unit`): Algorithmic boundary cases and test
         diversity (`deepseek-flash`).
      + ~10% budget for independent second-solution verification (holdout eligibility) and
        compiler-diagnostic teacher repairs (strictly `train_only=True`).
  - Deterministic double-run execution check in disposable `--network none --read-only`
    Docker `swift:6.4` sandbox (`eval/sandbox.py`, never on host macOS).
  - Exact compiler diagnostics paired with verified teacher repairs saved to
    `r4_repair_pairs.jsonl` (strictly training-only).
  - Pilot yield report (`r4_pilot_report.json` & `r4_pilot_report.md`) with cost per retained
    task by bucket/category, repair yield, independent-verification yield, and `$5`/`$10`
    volume projections.
"""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import math
import random
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from data_gen.dedup import CorpusDedupIndex, HeldOutDedup
from data_gen.deepseek_client import (
    BudgetExceededError,
    DeepSeekClient,
    ModelBudgetExceededError,
    OffPeakViolationError,
    estimate_cost_usd,
    is_off_peak_utc,
)
from data_gen.round3_deepseek_synth import (
    FLAGS_SWIFT5,
    TRACK_A_SYSTEM_PROMPT,
    TRACK_B_SYSTEM_PROMPT,
    _annotate_failure_lines,
    format_algo_prompt,
    parse_five_sections,
)
from data_gen.round4_lineage import (
    CHECKPOINT2_ELIGIBLE,
    CHECKPOINT3_ELIGIBLE,
    LineageValidationError,
    reconcile_continuation,
    validate_record_lineage_strict,
    verify_checkpoint2,
    verify_checkpoint3,
)
from data_gen.round4_queue import (
    BATCH3_QUEUE,
    BATCH4_QUEUE,
    R4QueueItem,
    QUEUE_SCHEMA_VERSION,
    batch3_queue,
    batch4_queue,
    build_queue_user_prompt,
    compute_rebalanced_bucket_weights,
    load_pending_queue_items,
)
from data_gen.round4_quality_gate import (
    R4_TRACK_A_SYSTEM_PROMPT,
    R4_TRACK_B_SYSTEM_PROMPT,
    check_parsed_task,
)
from data_gen.round4_split import DEFAULT_PRIOR_V3_FILES, cluster_candidate_families
from eval.benchmarks import SYSTEM_PROMPT, extract_code
from eval.sandbox import CompilePool, cleanup_job, run_binary, swift_version
from scripts.colab_phase1_data import UNIT_PASS_MARKER, assemble_unit_test_swift
from scripts.colab_round2_data import format_context_prompt, has_redeclaration

# Independent verifier system prompt (identical across calls for prefix caching;
# receives ONLY the user prompt — never the primary solution or tests).
INDEPENDENT_VERIFIER_SYSTEM_PROMPT = (
    "You are an expert Swift 6.4 engineer solving a self-contained Swift programming task for "
    "Linux Foundation (`swiftc -swift-version 5 -Onone`). "
    "Follow all pre-existing declarations in the prompt exactly without redeclaring any of them. "
    "Return ONLY the complete Swift implementation inside a single ```swift code block. "
    "Do not include tests, assertions, print statements, or a main function."
)

# ---------------------------------------------------------------------------
# Round 4 Fresh Curricula (distinct from Round 3 topics; targets 3B v3 failure modes)
# ---------------------------------------------------------------------------

BUCKET_1_DOMAINS: list[tuple[str, list[str]]] = [
    (
        "Protocols, Associated Types & Scope",
        [
            "protocol RecordCodec with associatedtype Raw and Model plus a VersionedMigrator upgrading v1/v2 payloads",
            "protocol AccessPolicy with associatedtype Subject and Resource plus a CascadingPolicyEvaluator with explicit deny precedence",
            "protocol GraphEdgeWeight with associatedtype Cost: AdditiveArithmetic & Comparable plus a ConstrainedPathFinder",
            "protocol SnapshotStore with associatedtype Key: Hashable and Snapshot plus a DeltaCompactingStore",
            "protocol StreamAggregator with associatedtype Input and Output plus a TumblingWindowAggregator keyed by timestamp bucket",
            "protocol CommandHandler with associatedtype Command and ResultValue plus a MiddlewareDispatchBus",
            "protocol ConflictResolver with associatedtype Revision plus a ThreeWayMergeEngine returning merged state or conflict list",
            "protocol IndexPredicate with associatedtype Row plus a CompositeIndexScanner supporting range and equality filters",
            "protocol SerializationFormat with associatedtype Wire plus a FramedEnvelopeCodec with magic header validation",
            "protocol ResourceLeasePolicy with associatedtype Token: Hashable plus a DeterministicLeaseManager using injected timestamps",
        ],
    ),
    (
        "Generics & Where Constraints",
        [
            "generic PriorityDeque<Element: Comparable> supporting push, popMin, popMax, and bounded capacity eviction",
            "generic TypedEventLog<ID: Hashable, Payload: Equatable> supporting append, replay(since:), and compactKeepingLatest",
            "generic ColumnTable<RowKey: Hashable, ColKey: Hashable, Cell> supporting row/column projection and sparse pivot",
            "generic DiffableSet<Element: Hashable> computing minimal insert/remove/keep steps and applying patches idempotently",
            "generic MemoTable<Key: Hashable, Value> with explicit TTL expiry using virtual clock timestamps and hit-rate metrics",
            "generic WeightedSelector<Item> performing deterministic weighted selection given a caller-supplied Double in [0, 1)",
            "generic PartitionedRing<Key: Hashable, Value> maintaining per-key bounded ring buffers with global entry cap",
            "generic MonotonicCache<Key: Comparable, Value> supporting floorEntry(for:) and ceilingEntry(for:) via binary search",
            "generic HierarchicalMap<Segment: Hashable, Value> supporting path lookup, wildcard fallback, and subtree pruning",
            "generic ScopedRegistry<Tag: Hashable, Service> supporting nested child scopes with parent fallback and shadowing",
        ],
    ),
    (
        "Foundation & Codable Interop",
        [
            "Codable TelemetryBatch with custom CodingKeys, ISO-8601-like string or epoch-seconds timestamp decoding, and unknown-metric preservation",
            "Codable PolymorphicAction enum decoding discriminator field `kind` with graceful `.unknown(String)` fallback and round-trip encoding",
            "Codable DecimalInvoice using Foundation Decimal for exact tax/discount arithmetic without Double rounding drift",
            "URLComponentsRouteBuilder constructing and parsing typed REST paths, sorted query parameters, and percent-encoded segments",
            "Foundation Data VarIntCodec encoding/decoding unsigned LEB128 and signed ZigZag integers with truncation error checks",
            "Codable StrictConfigDocument validating required vs optional keys, enum string values, and rejecting negative port/timeout fields",
            "Codable PatchableProfile supporting explicit JSON `null` vs omitted key distinction via a custom PatchField<T> enum",
            "Foundation Data FrameStreamDecoder extracting length-prefixed frames with CRC32-like checksum verification across partial chunks",
            "Codable MultiCurrencyLedger decoding string-formatted minor units and enforcing currency-matched totals",
            "Foundation CharacterSet & Scanner-free TokenReader parsing structured key=value;tag=a,b log lines into Codable structs",
        ],
    ),
    (
        "Multi-Type Domain Contexts",
        [
            "QuotaEnforcer conforming to BillingGate using pre-existing TenantID, PlanTier, UsageEvent, and GateError declarations",
            "ReleaseRolloutPlanner conforming to RolloutService using pre-existing Artifact, Stage, HealthSignal, and RolloutError types",
            "DependencyResolver conforming to PackageSolver using pre-existing PackageSpec, VersionRange, LockEntry, and SolverError types",
            "SeatReservationEngine conforming to VenueBooking using pre-existing SeatID, SectionRule, HoldRecord, and BookingError types",
            "AlertDeduplicator conforming to IncidentSink using pre-existing Fingerprint, AlertEvent, SilenceRule, and IncidentState types",
            "CacheInvalidationBroker conforming to TagInvalidator using pre-existing CacheKey, Tag, Generation, and BrokerStats types",
            "SchemaCompatibilityChecker conforming to RegistryGuard using pre-existing FieldDef, SchemaVersion, CompatMode, and CompatIssue types",
            "ShippingRateEngine conforming to CarrierQuoter using pre-existing Parcel, Zone, RateBracket, and QuoteError types",
            "WorkflowDAGExecutor conforming to PipelineRunner using pre-existing NodeID, NodeSpec, RunStatus, and ExecutionPlan types",
            "DocumentACLManager conforming to PermissionService using pre-existing UserID, GroupID, Role, and ACLDecision types",
        ],
    ),
]

BUCKET_2_DOMAINS: list[tuple[str, list[str]]] = [
    (
        "Optionals, Typed Errors & Value Semantics",
        [
            "CopyOnWriteMatrix<Element: Equatable> struct with private reference storage and isKnownUniquelyReferenced mutation safety",
            "NonEmptyArray<Element> struct guaranteeing head + tail invariants with map, compactMap, and safe first/last accessors",
            "StrictMoneyAllocator splitting integer cents across weighted ratios with deterministic remainder distribution and typed AllocationError",
            "FormValidator accumulating typed FieldValidationError values across optional trimmed inputs with short-circuit and full modes",
            "TransactionalMap<Key: Hashable, Value> struct supporting nested savepoints, commit, and rollback with pure value semantics",
            "TypedEnvReader reading from an injected [String: String] dictionary into Int/Double/Bool/URL-like enums with detailed EnvError",
            "BoundedRangeSet struct representing sorted merged ClosedRange<Int> values with complement(within:) and clamping",
            "OptionalChainEvaluator resolving dotted field paths through nested enum JSON-like values returning typed LookupError on type mismatch",
        ],
    ),
    (
        "Unicode, String.Index & Parsing",
        [
            "GraphemeWindowSlicer slicing Swift Strings by grapheme cluster offsets (emoji/combining marks) without Int-indexing crashes",
            "StructuredLogParser parsing logfmt lines (`level=info msg=\"hello world\" retries=3`) handling escaped quotes and typed errors",
            "SemanticLineWrapper breaking lines at grapheme width limits while preserving fenced code blocks and indentation",
            "UnicodeIdentifierNormalizer converting mixed camelCase/snake_case/kebab-case strings with accented characters into canonical tokens",
            "TemplateBraceParser parsing balanced `{name:format}` placeholders with escaped `{{` and `}}` braces and missing-key errors",
            "CronFieldParser parsing single cron fields (`*/5`, `1-10/2`, `1,3,5`) into sorted valid integer sets with bounds validation",
            "DurationSpecFormatter parsing and formatting compound durations (`1d2h30m`, `500ms`) with overflow and zero-value handling",
            "QuotedCommandSplitter splitting shell-like command strings with single quotes, double quotes, and backslash escapes",
        ],
    ),
    (
        "Collections, Slices & Closures",
        [
            "SliceSafeChunker operating on ArraySlice<Element> with non-zero startIndex to perform windowed stats and subslice extraction",
            "OrderPreservingCounter<Key: Hashable> tracking counts, mostCommon(k:), and merge(with:combining:) closures",
            "LazyTransformPipeline<Input, Output> composing throwing transform closures with error-capture and partition(success/failure)",
            "DeterministicRetryRunner executing an injected () throws -> T closure with exponential backoff schedule and virtual sleep hook",
            "EventDebouncer<Payload> using an injected virtual clock and emit closure to coalesce burst events within a quiet window",
            "IndexedTableJoiner joining two arrays by KeyPath-extracted keys supporting inner, left, and anti-join modes",
            "PriorityBatcher<Item> grouping items into bounded batches by priority closure and max weight threshold",
            "KeyedRateAggregator aggregating (key, timestamp, value) tuples into fixed time-bucket summaries via custom reducer closures",
        ],
    ),
    (
        "Deterministic Concurrency & Synchronization",
        [
            "ThreadSafeGaugeRegistry using NSLock for concurrent increment/decrement/set/snapshot verified via DispatchQueue.concurrentPerform",
            "ConcurrentTaskLedger using NSLock tracking pending/running/completed task IDs with idempotent transitions under parallel access",
            "LockedCircularHistory<Entry> using NSLock preserving last N entries and exact dropped count under concurrent appends",
            "ConcurrentCircuitBreaker using NSLock and injected virtual clock supporting thread-safe recordSuccess/recordFailure/allowRequest",
            "SynchronizedKeyedLocks<Key: Hashable> using NSLock to serialize per-key critical sections while returning deterministic results",
            "ConcurrentSlidingWindowCounter using NSLock and explicit timestamp buckets verified under DispatchQueue.concurrentPerform",
            "ThreadSafePublisher<Event> using NSLock for subscribe/unsubscribe/publish with snapshot delivery preventing deadlock on re-entry",
            "ConcurrentWorkPoolLimiter using NSLock enforcing maxInFlight permits with tryAcquire/release and peak concurrency tracking",
        ],
    ),
]

BUCKET_3_DOMAINS: list[tuple[str, list[str]]] = [
    (
        "Boundary & Edge-Case Arrays/Strings",
        [
            "find longest contiguous subarray whose absolute difference between max and min is <= limit, handling empty/negative/all-equal inputs",
            "compute minimum window length containing at least one occurrence of every distinct element in an array (ties and singletons)",
            "find the k closest elements to target x in a sorted array with tie-breaking toward smaller values and out-of-bounds k",
            "merge K sorted lists of intervals and return both merged union and uncovered gaps within [minStart, maxEnd]",
            "normalize and compare two dotted version strings with numeric segments and optional pre-release tags",
            "find maximum sum of a non-empty circular subarray handling all-negative arrays without returning 0",
            "partition an array around a pivot into (<, ==, >) stably while preserving original relative order in each partition",
            "compute exact run-length diff between two strings reporting minimal replacement/insert/delete spans",
        ],
    ),
    (
        "Graphs, Intervals & Scheduling Boundaries",
        [
            "find all nodes in a directed graph that cannot reach any cycle (eventual safe nodes) returning sorted indices",
            "compute shortest path in a 0-1 weighted graph using a double-ended queue returning -1 for unreachable or invalid nodes",
            "schedule tasks with deadlines and profits to maximize total profit returning both max profit and chosen task count",
            "find minimum number of intervals from a pool needed to completely cover [0, target], returning -1 if impossible",
            "compute longest increasing path length in a 2D integer matrix handling empty grids and equal-neighbor plateaus",
            "detect whether a directed graph has a unique topological ordering and return it or nil if ambiguous/cyclic",
            "compute minimum fuel stops to reach target distance given sorted stations [(pos, fuel)] and initial fuel",
            "find the smallest set of vertices from which all nodes in a DAG are reachable, handling isolated vertices",
        ],
    ),
    (
        "Numeric, Bitwise & Combinatorial Boundaries",
        [
            "compute exact integer nth root floor(x^(1/n)) for non-negative Int using overflow-safe multiplication checks",
            "add and multiply two arbitrary-length decimal integer strings handling leading zeros, zero, and negative signs",
            "find the smallest positive integer not representable as a subset sum of sorted positive integers",
            "evaluate a boolean expression string with 't', 'f', '!', '&(...)', '|(...)' returning nil on malformed syntax",
            "compute modular inverse a^(-1) mod m using extended GCD returning nil when gcd(a, m) != 1 or m <= 1",
            "count integers in [low, high] with strictly increasing decimal digits handling negative bounds and low > high",
            "compute minimum number of perfect squares summing to n with n <= 0 returning 0",
            "find the k-th permutation sequence of 1...n in lexicographical order returning nil if k is out of range",
        ],
    ),
    (
        "Parsing, Stacks & Tree Boundaries",
        [
            "decode a nested key-value bracket syntax like `a(b(c,d),e)` into a canonical indented outline string or nil on syntax error",
            "compute maximum width of a binary tree represented as an optional level-order array `[Int?]` without integer overflow",
            "find the minimum number of bracket swaps to balance a string of equal '[' and ']' counts",
            "evaluate a postfix expression with variables looked up in `[String: Int]` returning nil on division by zero or stack underflow",
            "serialize and reconstruct a BST from its preorder traversal `[Int]` and return postorder traversal verifying BST validity",
            "find the longest balanced substring containing equal counts of '0' and '1' using prefix-difference indexing",
            "simplify nested boolean interval expressions (union/intersection of closed Int ranges) into canonical disjoint ranges",
            "compute the span of consecutive prior days with price <= today for every day, handling empty and constant series",
        ],
    ),
]


@dataclass(frozen=True)
class R4SeedSpec:
    seed_id: str
    bucket: str  # "ctx_decl_protocols_codable" | "ctx_idioms_concurrency" | "algo_boundaries"
    track: str   # "context_unit" | "algo_unit"
    category: str
    topic: str
    difficulty: str
    variant: int
    model: str


def select_model_for_seed(
    bucket: str,
    difficulty: str,
    *,
    model_pro: str = "deepseek-v4-pro",
    model_flash: str = "deepseek-flash",
) -> str:
    """Route difficult context tasks to Pro and simpler/algo tasks to Flash (ROUND4.md §2)."""
    if bucket == "ctx_decl_protocols_codable":
        return model_flash if difficulty == "easy" else model_pro
    if bucket == "ctx_idioms_concurrency":
        return model_pro if difficulty == "hard" else model_flash
    return model_flash


def build_r4_curriculum(
    n_per_bucket: int = 200,
    *,
    seed: int = 202604,
    model_pro: str = "deepseek-v4-pro",
    model_flash: str = "deepseek-flash",
) -> list[R4SeedSpec]:
    """Deterministically build interleaved Round 4 seeds across all three §2 buckets."""
    rng = random.Random(seed)
    diffs = ["easy", "medium", "medium", "hard"]

    bucket_defs: list[tuple[str, str, str, list[tuple[str, list[str]]]]] = [
        ("ctx_decl_protocols_codable", "context_unit", "r4_b1", BUCKET_1_DOMAINS),
        ("ctx_idioms_concurrency", "context_unit", "r4_b2", BUCKET_2_DOMAINS),
        ("algo_boundaries", "algo_unit", "r4_b3", BUCKET_3_DOMAINS),
    ]

    per_bucket_lists: list[list[R4SeedSpec]] = []
    for bucket_name, track, prefix, domains in bucket_defs:
        pool = [(cat, topic) for cat, topics in domains for topic in topics]
        specs: list[R4SeedSpec] = []
        variant = 0
        while len(specs) < n_per_bucket:
            order = list(pool)
            rng.shuffle(order)
            variant += 1
            for cat, topic in order:
                if len(specs) >= n_per_bucket:
                    break
                idx = len(specs)
                diff = diffs[(idx + variant) % len(diffs)]
                model = select_model_for_seed(
                    bucket_name, diff, model_pro=model_pro, model_flash=model_flash
                )
                specs.append(
                    R4SeedSpec(
                        seed_id=f"{prefix}_{idx:04d}",
                        bucket=bucket_name,
                        track=track,
                        category=cat,
                        topic=topic,
                        difficulty=diff,
                        variant=variant,
                        model=model,
                    )
                )
        per_bucket_lists.append(specs)

    # Interleave 1:1:1 across buckets so partial/pilot runs stay balanced in both spend & tracks.
    interleaved: list[R4SeedSpec] = []
    for i in range(n_per_bucket):
        for blist in per_bucket_lists:
            if i < len(blist):
                interleaved.append(blist[i])
    return interleaved


def build_r4_user_prompt(spec: R4SeedSpec) -> str:
    if spec.track == "context_unit":
        angles = [
            "Provide concrete pre-existing protocols/types in ===CONTEXT=== and implement a conforming struct or class in ===SOLUTION=== without redeclaring any context symbol.",
            "Include a typed Error enum and domain structs in ===CONTEXT===, testing both happy paths and exact error cases in ===TESTS=== via `do/catch`.",
            "Emphasize Swift 6.4 compilation precision: explicit mutating methods, generic `where` constraints, non-redeclaration, and boundary cases.",
            "Design a crisp, unambiguous specification with distinctive type names and 6-10 deterministic edge-case assertions.",
        ]
        angle = angles[(spec.variant - 1) % len(angles)]
        return (
            f"Create a {spec.difficulty}-difficulty Swift task in category '{spec.category}'.\n"
            f"Core concept: {spec.topic}.\n"
            f"Design focus (variant #{spec.variant}): {angle}\n"
            "Requirements: unambiguous behavior, 100% deterministic tests, and ===SOLUTION=== must NEVER redeclare anything from ===CONTEXT===."
        )
    twists = [
        "Focus heavily on boundary cases (empty input, single element, negative/zero values, duplicates, tie-breaking).",
        "Give a crisp, unambiguous specification with distinctive Swift function name and exact edge-case behavior.",
        "Emphasize Swift type safety (Optional returns on invalid inputs, ArraySlice/Character safety, overflow avoidance).",
        "Include at least 8 diverse, mathematically verified deterministic `assert(...)` statements covering corner cases.",
    ]
    twist = twists[(spec.variant - 1) % len(twists)]
    return (
        f"Create a {spec.difficulty}-difficulty algorithmic Swift function task in category '{spec.category}'.\n"
        f"Core algorithm/skill: {spec.topic}.\n"
        f"Variation #{spec.variant}: {twist}\n"
        "Remember: ===CONTEXT=== must be `NONE`, and double-check every single assert() expected value."
    )


def verify_in_docker_deterministic(
    pool: CompilePool,
    context: str,
    solution: str,
    tests: str,
    *,
    determinism_runs: int = 2,
) -> tuple[bool, str, str]:
    """Compile & execute inside disposable Docker swift:6.4 sandbox, checking determinism."""
    standalone_src = (
        f"import Foundation\n\n{context}\n\n{solution}\n"
        if context
        else f"import Foundation\n\n{solution}\n"
    )
    c0 = pool.compile(standalone_src, flags=FLAGS_SWIFT5)
    try:
        if not c0.ok:
            return False, "sol_compile_error", _annotate_failure_lines(standalone_src, c0.stderr)
    finally:
        cleanup_job(c0.job_dir)

    full_src = assemble_unit_test_swift(solution, tests, context=context)
    c1 = pool.compile(full_src, flags=FLAGS_SWIFT5)
    try:
        if not c1.ok:
            return False, "test_compile_error", _annotate_failure_lines(full_src, c1.stderr)
        for run_idx in range(max(1, determinism_runs)):
            res = run_binary(c1.job_dir, image=pool.image, run_timeout_s=5)
            if not (res.status == "ok" and UNIT_PASS_MARKER in res.stdout):
                raw_diag = res.stderr or res.stdout or f"exit_code={res.exit_code}"
                prefix = "flaky_run_" if run_idx > 0 else "run_"
                return False, f"{prefix}{res.status}", _annotate_failure_lines(full_src, raw_diag)
        return True, "pass", ""
    finally:
        cleanup_job(c1.job_dir)


def run_independent_verification(
    *,
    client: DeepSeekClient,
    pool: CompilePool,
    verifier_model: str,
    sft_user: str,
    context: str,
    tests: str,
    seed_id: str | None = None,
    root_id: str | None = None,
) -> tuple[bool, str, float]:
    """Independently solve the task from ONLY the user prompt and verify against tests in Docker."""
    msgs = [
        {"role": "system", "content": INDEPENDENT_VERIFIER_SYSTEM_PROMPT},
        {"role": "user", "content": sft_user},
    ]
    reply, u = client.chat(
        model=verifier_model,
        messages=msgs,
        temperature=0.2,
        max_tokens=1600,
        thinking=False,
        role="indep_verify",
        seed_id=seed_id,
        root_id=root_id,
    )
    cost = float(u["cost_usd"])
    indep_sol = extract_code(reply).strip()
    if not indep_sol or len(indep_sol.splitlines()) < 2:
        return False, "indep_empty", cost
    if context and has_redeclaration(context, indep_sol):
        return False, "indep_redeclaration", cost
    ok, status, _diag = verify_in_docker_deterministic(
        pool, context, indep_sol, tests, determinism_runs=1
    )
    return ok, ("indep_pass" if ok else f"indep_{status}"), cost


def load_prior_v3_index(prior_files: dict[str, Path] | None = None) -> CorpusDedupIndex:
    """Fail-closed load of prior v3 SFT/RL corpora into a CorpusDedupIndex."""
    files = prior_files or DEFAULT_PRIOR_V3_FILES
    idx = CorpusDedupIndex()
    for name, path in sorted(files.items()):
        if not path.exists():
            raise FileNotFoundError(f"Required prior v3 corpus '{name}' missing: {path}")
        count = 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                idx.add_record(rec, label=f"{name}:{rec.get('id', count)}")
                count += 1
        if count == 0:
            raise ValueError(f"Required prior v3 corpus '{name}' is empty: {path}")
    return idx


def process_one_r4_seed(
    spec: R4SeedSpec,
    client: DeepSeekClient,
    pool: CompilePool,
    public_dedup: HeldOutDedup,
    v3_index: CorpusDedupIndex,
    r4_index: CorpusDedupIndex,
    dedup_lock: threading.Lock,
    *,
    verifier_model: str = "deepseek-flash",
    max_repairs: int = 1,
    enable_independent_verify: bool = True,
) -> dict[str, Any]:
    """Generate, dedup (public + v3 + r4), Docker-verify, repair/indep-check a Round 4 seed."""
    is_ctx = spec.track == "context_unit"
    sys_prompt = TRACK_A_SYSTEM_PROMPT if is_ctx else TRACK_B_SYSTEM_PROMPT
    user_msg = build_r4_user_prompt(spec)
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_msg},
    ]

    gen_cost = 0.0
    repair_cost = 0.0
    verify_cost = 0.0
    total_in_hit = 0
    total_in_miss = 0
    total_out = 0

    reply, u = client.chat(
        model=spec.model,
        messages=messages,
        temperature=0.7,
        max_tokens=2000,
        thinking=False,
    )
    gen_cost += u["cost_usd"]
    total_in_hit += u["cache_hit_tokens"]
    total_in_miss += u["cache_miss_tokens"]
    total_out += u["completion_tokens"]

    def _fail_record(status: str, **extra: Any) -> dict[str, Any]:
        return {
            "seed_id": spec.seed_id,
            "bucket": spec.bucket,
            "track": spec.track,
            "category": spec.category,
            "difficulty": spec.difficulty,
            "model": spec.model,
            "status": status,
            "repaired": False,
            "repair_attempted": extra.pop("repair_attempted", False),
            "independently_verified": False,
            "indep_attempted": extra.pop("indep_attempted", False),
            "cost_usd": round(gen_cost + repair_cost + verify_cost, 6),
            "gen_cost_usd": round(gen_cost, 6),
            "repair_cost_usd": round(repair_cost, 6),
            "verify_cost_usd": round(verify_cost, 6),
            **extra,
        }

    parsed = parse_five_sections(reply, require_context=is_ctx)
    if not parsed:
        return _fail_record("parse_fail")

    task, ctx, entry, sol, tests = parsed
    sft_user = format_context_prompt(task, ctx, entry) if is_ctx else format_algo_prompt(task, entry)

    def _check_all_dedup(prompt_text: str, ctx_text: str, sol_text: str, tests_text: str) -> tuple[bool, str]:
        contam, reason = public_dedup.check(prompt_text, f"{ctx_text}\n{sol_text}\n{tests_text}")
        if contam:
            return True, f"public:{reason}"
        cand_rec = {
            "id": spec.seed_id,
            "user": prompt_text,
            "context": ctx_text,
            "assistant": f"```swift\n{sol_text}\n```",
            "tests": tests_text,
        }
        v3_hit, v3_reason = v3_index.check_record(cand_rec)
        if v3_hit:
            return True, f"v3:{v3_reason}"
        with dedup_lock:
            r4_hit, r4_reason = r4_index.check_record(cand_rec)
        if r4_hit:
            return True, f"r4_dup:{r4_reason}"
        return False, ""

    hit, hit_reason = _check_all_dedup(sft_user, ctx, sol, tests)
    if hit:
        status_tag = (
            "dedup_dropped_public"
            if hit_reason.startswith("public:")
            else ("dedup_dropped_v3" if hit_reason.startswith("v3:") else "dedup_dropped_r4_dup")
        )
        return _fail_record(status_tag, reason=hit_reason)

    ok, status, diag = verify_in_docker_deterministic(pool, ctx, sol, tests, determinism_runs=2)

    repaired = False
    repair_attempted = False
    repair_pair: dict[str, Any] | None = None
    orig_broken_sol = sol
    orig_fail_status = status
    orig_fail_diag = diag

    attempt = 0
    while not ok and attempt < max_repairs:
        attempt += 1
        repair_attempted = True
        repair_user = (
            f"The Swift 6.4 Linux verifier failed with status `{status}`:\n"
            f"```\n{diag[:1800]}\n```\n\n"
            "Inspect the exact failing line above carefully (check whether the bug is in ===SOLUTION=== or ===TESTS===). "
            "Fix the bug cleanly and return ALL FIVE sections (`===TASK===`, `===CONTEXT===`, "
            "`===ENTRYPOINT===`, `===SOLUTION===`, `===TESTS===`) completely. "
            "Keep ===SOLUTION=== free of redeclarations and assertions, wrap any throwing test calls in `do/catch` or `try?`, and ensure every assert() passes deterministically."
        )
        repair_msgs = messages + [
            {"role": "assistant", "content": reply},
            {"role": "user", "content": repair_user},
        ]
        reply2, u2 = client.chat(
            model=spec.model,
            messages=repair_msgs,
            temperature=0.3,
            max_tokens=2000,
            thinking=False,
        )
        repair_cost += u2["cost_usd"]
        total_in_hit += u2["cache_hit_tokens"]
        total_in_miss += u2["cache_miss_tokens"]
        total_out += u2["completion_tokens"]

        parsed2 = parse_five_sections(reply2, require_context=is_ctx)
        if not parsed2:
            status = "repair_parse_fail"
            break
        task, ctx, entry, sol, tests = parsed2
        sft_user = format_context_prompt(task, ctx, entry) if is_ctx else format_algo_prompt(task, entry)
        hit2, hit_reason2 = _check_all_dedup(sft_user, ctx, sol, tests)
        if hit2:
            status = "repair_dedup_dropped"
            diag = hit_reason2
            break
        ok, status, diag = verify_in_docker_deterministic(pool, ctx, sol, tests, determinism_runs=2)
        if ok:
            repaired = True
            repair_pair = {
                "id": f"{spec.seed_id}_repair1",
                "parent_id": spec.seed_id,
                "family_id": f"fam_{hashlib.sha256(f'id:{spec.seed_id}'.encode('utf-8')).hexdigest()[:16]}",
                "bucket": spec.bucket,
                "track": spec.track,
                "category": spec.category,
                "difficulty": spec.difficulty,
                "train_only": True,
                "teacher": spec.model,
                "failure_status": orig_fail_status,
                "compiler_diagnostic": orig_fail_diag[:1800],
                "user": sft_user,
                "context": ctx,
                "broken_solution": orig_broken_sol,
                "repaired_solution": sol,
                "tests": tests,
                "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            }

    if not ok:
        return _fail_record(status, diag=diag[:300], repair_attempted=repair_attempted)

    # Independent second-solution verification on clean (non-repaired) candidates for holdout eligibility
    independently_verified = False
    indep_attempted = False
    indep_status = "skipped_repaired" if repaired else "skipped"
    if not repaired and enable_independent_verify:
        indep_attempted = True
        try:
            indep_ok, indep_status, v_cost = run_independent_verification(
                client=client,
                pool=pool,
                verifier_model=verifier_model,
                sft_user=sft_user,
                context=ctx,
                tests=tests,
            )
            verify_cost += v_cost
            independently_verified = indep_ok
        except BudgetExceededError:
            # Keep the already-verified primary task as train_only if budget ran out right before indep check
            indep_status = "skipped_budget"
            independently_verified = False

    # Atomically check & register into r4_index so concurrent workers cannot emit near-duplicates
    family_id = f"fam_{hashlib.sha256(f'id:{spec.seed_id}'.encode('utf-8')).hexdigest()[:16]}"
    prompt_hash = hashlib.sha256(sft_user.encode("utf-8")).hexdigest()[:16]
    train_only = bool(repaired or not independently_verified)
    now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
    source_tag = f"r4_deepseek_{spec.bucket}"

    sft_record = {
        "id": spec.seed_id,
        "family_id": family_id,
        "source": source_tag,
        "bucket": spec.bucket,
        "track": spec.track,
        "category": spec.category,
        "difficulty": spec.difficulty,
        "teacher": spec.model,
        "independently_verified": independently_verified,
        "independent_verifier": verifier_model if indep_attempted else None,
        "independent_status": indep_status,
        "repaired": repaired,
        "train_only": train_only,
        "system": SYSTEM_PROMPT,
        "user": sft_user,
        "context": ctx,
        "assistant": f"```swift\n{sol}\n```",
        "tests": tests,
        "verified": "compile_and_test_deterministic",
        "prompt_hash": prompt_hash,
        "created_utc": now_iso,
    }
    rl_record = {
        "id": spec.seed_id,
        "family_id": family_id,
        "source": source_tag,
        "bucket": spec.bucket,
        "track": spec.track,
        "category": spec.category,
        "difficulty": spec.difficulty,
        "kind": "unit_assert",
        "independently_verified": independently_verified,
        "repaired": repaired,
        "train_only": train_only,
        "system": SYSTEM_PROMPT,
        "user": sft_user,
        "context": ctx,
        "tests": tests,
        "pass_marker": UNIT_PASS_MARKER,
        "prompt_hash": prompt_hash,
        "created_utc": now_iso,
    }

    with dedup_lock:
        r4_hit, r4_reason = r4_index.check_record(sft_record)
        if r4_hit:
            return _fail_record(
                "dedup_dropped_r4_dup",
                reason=f"r4_dup:{r4_reason}",
                repair_attempted=repair_attempted,
            )
        r4_index.add_record(sft_record, label=spec.seed_id)

    return {
        "seed_id": spec.seed_id,
        "family_id": family_id,
        "bucket": spec.bucket,
        "track": spec.track,
        "category": spec.category,
        "difficulty": spec.difficulty,
        "model": spec.model,
        "status": "pass",
        "repaired": repaired,
        "repair_attempted": repair_attempted,
        "independently_verified": independently_verified,
        "indep_attempted": indep_attempted,
        "indep_status": indep_status,
        "train_only": train_only,
        "cost_usd": round(gen_cost + repair_cost + verify_cost, 6),
        "gen_cost_usd": round(gen_cost, 6),
        "repair_cost_usd": round(repair_cost, 6),
        "verify_cost_usd": round(verify_cost, 6),
        "cache_hit_tokens": total_in_hit,
        "cache_miss_tokens": total_in_miss,
        "completion_tokens": total_out,
        "prompt_hash": prompt_hash,
        "sft": sft_record,
        "rl": rl_record,
        "repair_pair": repair_pair,
    }


def build_pilot_report(
    all_state: list[dict[str, Any]],
    all_sft: list[dict[str, Any]],
    all_rl: list[dict[str, Any]],
    all_repairs: list[dict[str, Any]],
    *,
    stop_reason: str,
    elapsed_min: float,
    max_budget_usd: float,
    session_usage: dict[str, Any],
    balance_before: dict[str, Any],
    balance_after: dict[str, Any],
) -> dict[str, Any]:
    """Compute Round 4 §2 yield report: counts, cost/task by bucket & category, projections."""
    total_attempted = len(all_state)
    total_retained = len(all_sft)
    total_rejected = total_attempted - total_retained
    total_usd = sum(float(r.get("cost_usd", 0.0)) for r in all_state)

    repair_attempted = sum(1 for r in all_state if r.get("repair_attempted"))
    repaired_passes = sum(1 for r in all_state if r.get("status") == "pass" and r.get("repaired"))
    indep_attempted = sum(1 for r in all_state if r.get("indep_attempted"))
    indep_passes = sum(1 for r in all_sft if r.get("independently_verified"))

    def _group_stats(key_fn) -> dict[str, dict[str, Any]]:
        att = Counter()
        ret = Counter()
        ind = Counter()
        rep = Counter()
        usd: dict[str, float] = defaultdict(float)
        for r in all_state:
            k = key_fn(r)
            att[k] += 1
            usd[k] += float(r.get("cost_usd", 0.0))
            if r.get("status") == "pass":
                ret[k] += 1
                if r.get("independently_verified"):
                    ind[k] += 1
                if r.get("repaired"):
                    rep[k] += 1
        out: dict[str, dict[str, Any]] = {}
        for k in sorted(att.keys()):
            out[k] = {
                "attempted": att[k],
                "retained": ret[k],
                "rejected": att[k] - ret[k],
                "retain_rate": round(ret[k] / att[k], 4) if att[k] else 0.0,
                "independently_verified": ind[k],
                "repaired_passes": rep[k],
                "usd_spent": round(usd[k], 5),
                "usd_per_retained": round(usd[k] / ret[k], 5) if ret[k] else None,
            }
        return out

    cost_per_retained = (total_usd / total_retained) if total_retained else None
    cost_per_indep = (total_usd / indep_passes) if indep_passes else None
    proj_at_5 = int(round(5.0 / cost_per_retained)) if cost_per_retained else 0
    proj_at_10 = int(round(10.0 / cost_per_retained)) if cost_per_retained else 0
    proj_indep_at_5 = int(round(5.0 / cost_per_indep)) if cost_per_indep else 0

    return {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "stop_reason": stop_reason,
        "elapsed_min": round(elapsed_min, 2),
        "max_budget_usd": max_budget_usd,
        "summary": {
            "total_attempted": total_attempted,
            "unique_verified_retained": total_retained,
            "rl_verified_retained": len(all_rl),
            "rejected": total_rejected,
            "retain_rate": round(total_retained / total_attempted, 4) if total_attempted else 0.0,
            "independently_verified": indep_passes,
            "indep_attempted": indep_attempted,
            "indep_yield": round(indep_passes / indep_attempted, 4) if indep_attempted else 0.0,
            "repair_attempted": repair_attempted,
            "repaired_passes": repaired_passes,
            "repair_pairs_saved": len(all_repairs),
            "repair_yield": round(repaired_passes / repair_attempted, 4) if repair_attempted else 0.0,
            "total_usd_spent": round(total_usd, 5),
            "usd_per_retained_task": round(cost_per_retained, 5) if cost_per_retained else None,
            "usd_per_indep_verified_task": round(cost_per_indep, 5) if cost_per_indep else None,
            "projected_total_retained_at_5usd": proj_at_5,
            "projected_indep_verified_at_5usd": proj_indep_at_5,
            "projected_total_retained_at_10usd": proj_at_10,
        },
        "by_bucket": _group_stats(lambda r: str(r.get("bucket", "unknown"))),
        "by_track": _group_stats(lambda r: str(r.get("track", "unknown"))),
        "by_category": _group_stats(lambda r: str(r.get("category", "unknown"))),
        "by_model": _group_stats(lambda r: str(r.get("model", "unknown"))),
        "state_statuses": dict(Counter(r.get("status", "unknown") for r in all_state)),
        "session_usage": session_usage,
        "balance_before": balance_before,
        "balance_after": balance_after,
    }


def render_pilot_report_md(report: dict[str, Any]) -> str:
    s = report["summary"]
    cpr_all = f"${s['usd_per_retained_task']:.5f}" if s["usd_per_retained_task"] else "N/A"
    cpr_indep = f"${s['usd_per_indep_verified_task']:.5f}" if s["usd_per_indep_verified_task"] else "N/A"
    lines = [
        "# Round 4 §2 DeepSeek Synthesis Pilot Report",
        "",
        f"- **Generated (UTC):** `{report['generated_utc']}`",
        f"- **Stop reason:** `{report['stop_reason']}`",
        f"- **Elapsed:** `{report['elapsed_min']} min` | **Cap:** `${report['max_budget_usd']:.2f}` | **Tracked spend:** `${s['total_usd_spent']:.4f}`",
        "",
        "## Overall Yield & Projections",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Attempted seeds | {s['total_attempted']} |",
        f"| Unique verified retained | **{s['unique_verified_retained']}** ({s['retain_rate']*100:.1f}%) |",
        f"| Independently verified (holdout-eligible) | **{s['independently_verified']}** / {s['indep_attempted']} ({s['indep_yield']*100:.1f}%) |",
        f"| Repaired passes (train-only) | {s['repaired_passes']} / {s['repair_attempted']} ({s['repair_yield']*100:.1f}%) |",
        f"| Rejected | {s['rejected']} |",
        f"| Cost per retained task | {cpr_all} |",
        f"| Cost per independently verified task | {cpr_indep} |",
        f"| Projected retained at $5 | ~{s['projected_total_retained_at_5usd']} (~{s['projected_indep_verified_at_5usd']} holdout-eligible) |",
        f"| Projected retained at $10 | ~{s['projected_total_retained_at_10usd']} |",
        "",
        "## By Bucket",
        "",
        "| Bucket | Attempted | Retained | Rate | Indep Verified | Repaired | Spend ($) | $/Retained |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for bucket, st in report["by_bucket"].items():
        cpr = f"${st['usd_per_retained']:.5f}" if st["usd_per_retained"] is not None else "N/A"
        lines.append(
            f"| `{bucket}` | {st['attempted']} | {st['retained']} | {st['retain_rate']*100:.1f}% | "
            f"{st['independently_verified']} | {st['repaired_passes']} | ${st['usd_spent']:.4f} | {cpr} |"
        )
    lines.extend([
        "",
        "## By Category",
        "",
        "| Category | Attempted | Retained | Rate | Indep Verified | Spend ($) | $/Retained |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for cat, st in report["by_category"].items():
        cpr = f"${st['usd_per_retained']:.5f}" if st["usd_per_retained"] is not None else "N/A"
        lines.append(
            f"| {cat} | {st['attempted']} | {st['retained']} | {st['retain_rate']*100:.1f}% | "
            f"{st['independently_verified']} | ${st['usd_spent']:.4f} | {cpr} |"
        )
    lines.extend([
        "",
        "## Status Breakdown",
        "",
        "| Status | Count |",
        "|---|---:|",
    ])
    for st_name, cnt in sorted(report["state_statuses"].items(), key=lambda kv: (-kv[1], kv[0])):
        lines.append(f"| `{st_name}` | {cnt} |")
    lines.append("")
    return "\n".join(lines)


PROTECTED_PILOT_REPORT_NAMES: frozenset[str] = frozenset(
    {
        "r4_pilot_report.json",
        "r4_pilot_report.md",
        "round4_s2_pilot_report.md",
    }
)


def assert_not_pilot_report_path(path: Path | None) -> None:
    """Refuse to overwrite any frozen pilot report file during continuation runs."""
    if path is None:
        return
    if path.name in PROTECTED_PILOT_REPORT_NAMES:
        raise ValueError(
            f"Refusing to overwrite protected pilot report '{path}'. "
            "Use a separate continuation report path (e.g., results/round4_s2_continuation_report.md)."
        )


def process_one_r4_queue_item(
    item: R4QueueItem,
    client: DeepSeekClient,
    pool: CompilePool,
    public_dedup: HeldOutDedup,
    v3_index: CorpusDedupIndex,
    r4_index: CorpusDedupIndex,
    dedup_lock: threading.Lock,
    *,
    verifier_model: str = "deepseek-flash",
    model_flash: str = "deepseek-flash",
    max_repairs: int = 1,
    enable_independent_verify: bool = True,
    flash_verify_reserve_usd: float = 0.50,
    fallback_pro_to_flash: bool = True,
    use_revised_r4_prompts: bool = False,
    enable_quality_gate: bool = False,
) -> dict[str, Any]:
    """Generate, dedup (public + v3 + r4), Docker-verify, repair/indep-check a fresh queue root.

    Preserves shared `root_id`, `family_id`, and `root_fingerprint` across SFT, RL, repairs,
    and state rows, and validates every derived record fail-closed.
    """
    is_ctx = item.track == "context_unit"
    if use_revised_r4_prompts:
        sys_prompt = R4_TRACK_A_SYSTEM_PROMPT if is_ctx else R4_TRACK_B_SYSTEM_PROMPT
    else:
        sys_prompt = TRACK_A_SYSTEM_PROMPT if is_ctx else TRACK_B_SYSTEM_PROMPT
    user_msg = build_queue_user_prompt(item)
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_msg},
    ]

    active_model = item.model
    gen_cost = 0.0
    repair_cost = 0.0
    verify_cost = 0.0
    total_in_hit = 0
    total_in_miss = 0
    total_out = 0

    try:
        reply, u = client.chat(
            model=active_model,
            messages=messages,
            temperature=0.7,
            max_tokens=2000,
            thinking=False,
            role="gen",
            seed_id=item.seed_id,
            root_id=item.root_id,
        )
    except ModelBudgetExceededError:
        if fallback_pro_to_flash and active_model != model_flash:
            active_model = model_flash
            reply, u = client.chat(
                model=active_model,
                messages=messages,
                temperature=0.7,
                max_tokens=2000,
                thinking=False,
                role="gen",
                seed_id=item.seed_id,
                root_id=item.root_id,
            )
        else:
            raise

    gen_cost += u["cost_usd"]
    total_in_hit += u["cache_hit_tokens"]
    total_in_miss += u["cache_miss_tokens"]
    total_out += u["completion_tokens"]

    def _fail_record(status: str, **extra: Any) -> dict[str, Any]:
        return {
            "seed_id": item.seed_id,
            "root_id": item.root_id,
            "family_id": item.family_id,
            "root_fingerprint": item.root_fingerprint,
            "queue_version": item.queue_version,
            "batch_id": item.batch_id,
            "bucket": item.bucket,
            "track": item.track,
            "category": item.category,
            "difficulty": item.difficulty,
            "requested_model": item.model,
            "model": active_model,
            "status": status,
            "repaired": False,
            "repair_attempted": extra.pop("repair_attempted", False),
            "independently_verified": False,
            "indep_attempted": extra.pop("indep_attempted", False),
            "cost_usd": round(gen_cost + repair_cost + verify_cost, 6),
            "gen_cost_usd": round(gen_cost, 6),
            "repair_cost_usd": round(repair_cost, 6),
            "verify_cost_usd": round(verify_cost, 6),
            **extra,
        }

    parsed = parse_five_sections(reply, require_context=is_ctx)
    if not parsed:
        return _fail_record("parse_fail")

    task, ctx, entry, sol, tests = parsed
    sft_user = format_context_prompt(task, ctx, entry) if is_ctx else format_algo_prompt(task, entry)

    def _check_all_dedup(prompt_text: str, ctx_text: str, sol_text: str, tests_text: str) -> tuple[bool, str]:
        contam, reason = public_dedup.check(prompt_text, f"{ctx_text}\n{sol_text}\n{tests_text}")
        if contam:
            return True, f"public:{reason}"
        cand_rec = {
            "id": item.seed_id,
            "root_id": item.root_id,
            "family_id": item.family_id,
            "user": prompt_text,
            "context": ctx_text,
            "assistant": f"```swift\n{sol_text}\n```",
            "tests": tests_text,
        }
        v3_hit, v3_reason = v3_index.check_record(cand_rec)
        if v3_hit:
            return True, f"v3:{v3_reason}"
        with dedup_lock:
            r4_hit, r4_reason = r4_index.check_record(cand_rec)
        if r4_hit:
            return True, f"r4_dup:{r4_reason}"
        return False, ""

    hit, hit_reason = _check_all_dedup(sft_user, ctx, sol, tests)
    if hit:
        status_tag = (
            "dedup_dropped_public"
            if hit_reason.startswith("public:")
            else ("dedup_dropped_v3" if hit_reason.startswith("v3:") else "dedup_dropped_r4_dup")
        )
        return _fail_record(status_tag, reason=hit_reason)

    gate_status: str | None = None
    gate_reasons: list[str] = []
    gate_defect_classes: list[str] = []

    def _gate_fields() -> dict[str, Any]:
        if not enable_quality_gate or gate_status is None:
            return {}
        return {
            "quality_gate_status": gate_status,
            "quality_gate_reasons": list(gate_reasons),
            "quality_gate_defect_classes": list(gate_defect_classes),
        }

    if enable_quality_gate:
        gate_res = check_parsed_task(
            track=item.track,
            task=task,
            context=ctx,
            entrypoint=entry,
            solution=sol,
            tests=tests,
            user_prompt=sft_user,
        )
        gate_status = gate_res.status
        gate_defect_classes = list(gate_res.defect_classes)
        if gate_res.status == "reject":
            gate_reasons = list(gate_res.reject_reasons)
            return _fail_record(
                "quality_gate_rejected",
                gate_status="reject",
                gate_reasons=list(gate_res.reject_reasons),
                gate_defect_classes=list(gate_defect_classes),
                **_gate_fields(),
            )
        if gate_res.status == "review":
            gate_reasons = list(gate_res.review_reasons)
        else:
            gate_reasons = []

    ok, status, diag = verify_in_docker_deterministic(pool, ctx, sol, tests, determinism_runs=2)

    repaired = False
    repair_attempted = False
    repair_skipped_reserve = False
    repair_pair: dict[str, Any] | None = None
    orig_broken_sol = sol
    orig_fail_status = status
    orig_fail_diag = diag

    attempt = 0
    while not ok and attempt < max_repairs:
        repair_user = (
            f"The Swift 6.4 Linux verifier failed with status `{status}`:\n"
            f"```\n{diag[:1800]}\n```\n\n"
            "Inspect the exact failing line above carefully (check whether the bug is in ===SOLUTION=== or ===TESTS===). "
            "Fix the bug cleanly and return ALL FIVE sections (`===TASK===`, `===CONTEXT===`, "
            "`===ENTRYPOINT===`, `===SOLUTION===`, `===TESTS===`) completely. "
            "Keep ===SOLUTION=== free of redeclarations and assertions, wrap any throwing test calls in `do/catch` or `try?`, and ensure every assert() passes deterministically."
        )
        repair_msgs = messages + [
            {"role": "assistant", "content": reply},
            {"role": "user", "content": repair_user},
        ]
        # Prioritize independent verification over repairs when remaining budget nears the Flash verify reserve
        repair_model = model_flash if active_model != model_flash else active_model
        if flash_verify_reserve_usd > 0 and not client.can_afford_with_reserve(
            repair_model, repair_msgs, 2000, reserve_floor_usd=flash_verify_reserve_usd
        ):
            repair_skipped_reserve = True
            break

        attempt += 1
        repair_attempted = True
        try:
            reply2, u2 = client.chat(
                model=repair_model,
                messages=repair_msgs,
                temperature=0.3,
                max_tokens=2000,
                thinking=False,
                role="repair",
                seed_id=item.seed_id,
                root_id=item.root_id,
            )
        except ModelBudgetExceededError:
            repair_skipped_reserve = True
            break

        repair_cost += u2["cost_usd"]
        total_in_hit += u2["cache_hit_tokens"]
        total_in_miss += u2["cache_miss_tokens"]
        total_out += u2["completion_tokens"]

        parsed2 = parse_five_sections(reply2, require_context=is_ctx)
        if not parsed2:
            status = "repair_parse_fail"
            break
        task, ctx, entry, sol, tests = parsed2
        sft_user = format_context_prompt(task, ctx, entry) if is_ctx else format_algo_prompt(task, entry)
        hit2, hit_reason2 = _check_all_dedup(sft_user, ctx, sol, tests)
        if hit2:
            status = "repair_dedup_dropped"
            diag = hit_reason2
            break
        if enable_quality_gate:
            gate_res2 = check_parsed_task(
                track=item.track,
                task=task,
                context=ctx,
                entrypoint=entry,
                solution=sol,
                tests=tests,
                user_prompt=sft_user,
            )
            gate_status = gate_res2.status
            gate_defect_classes = list(gate_res2.defect_classes)
            if gate_res2.status == "reject":
                gate_reasons = list(gate_res2.reject_reasons)
                status = "repair_quality_gate_rejected"
                diag = "; ".join(gate_res2.reject_reasons)
                break
            gate_reasons = list(gate_res2.review_reasons) if gate_res2.status == "review" else []
        ok, status, diag = verify_in_docker_deterministic(pool, ctx, sol, tests, determinism_runs=2)
        if ok:
            repaired = True
            repair_pair = {
                "id": f"{item.seed_id}_repair1",
                "parent_id": item.seed_id,
                "root_id": item.root_id,
                "family_id": item.family_id,
                "root_fingerprint": item.root_fingerprint,
                "queue_version": item.queue_version,
                "batch_id": item.batch_id,
                "bucket": item.bucket,
                "track": item.track,
                "category": item.category,
                "difficulty": item.difficulty,
                "repaired": True,
                "independently_verified": False,
                "train_only": True,
                "teacher": repair_model,
                "failure_status": orig_fail_status,
                "compiler_diagnostic": orig_fail_diag[:1800],
                "user": sft_user,
                "context": ctx,
                "broken_solution": orig_broken_sol,
                "repaired_solution": sol,
                "tests": tests,
                "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            }
            validate_record_lineage_strict(repair_pair, require_verification_flags=True)

    if not ok:
        return _fail_record(
            status,
            diag=diag[:300],
            repair_attempted=repair_attempted,
            repair_skipped_reserve=repair_skipped_reserve,
            **_gate_fields(),
        )

    independently_verified = False
    indep_attempted = False
    indep_status = "skipped_repaired" if repaired else "skipped"
    if not repaired and enable_independent_verify:
        indep_attempted = True
        try:
            indep_ok, indep_status, v_cost = run_independent_verification(
                client=client,
                pool=pool,
                verifier_model=verifier_model,
                sft_user=sft_user,
                context=ctx,
                tests=tests,
                seed_id=item.seed_id,
                root_id=item.root_id,
            )
            verify_cost += v_cost
            independently_verified = indep_ok
        except BudgetExceededError:
            indep_status = "skipped_budget"
            independently_verified = False

    prompt_hash = hashlib.sha256(sft_user.encode("utf-8")).hexdigest()[:16]
    train_only = bool(repaired or not independently_verified)
    now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
    source_tag = f"r4_deepseek_{item.bucket}"

    sft_record = {
        "id": item.seed_id,
        "root_id": item.root_id,
        "family_id": item.family_id,
        "root_fingerprint": item.root_fingerprint,
        "queue_version": item.queue_version,
        "batch_id": item.batch_id,
        "source": source_tag,
        "bucket": item.bucket,
        "track": item.track,
        "category": item.category,
        "difficulty": item.difficulty,
        "requested_model": item.model,
        "teacher": active_model,
        "independently_verified": independently_verified,
        "independent_verifier": verifier_model if indep_attempted else None,
        "independent_status": indep_status,
        "repaired": repaired,
        "train_only": train_only,
        "system": SYSTEM_PROMPT,
        "user": sft_user,
        "context": ctx,
        "assistant": f"```swift\n{sol}\n```",
        "tests": tests,
        "verified": "compile_and_test_deterministic",
        "prompt_hash": prompt_hash,
        "created_utc": now_iso,
    }
    rl_record = {
        "id": item.seed_id,
        "root_id": item.root_id,
        "family_id": item.family_id,
        "root_fingerprint": item.root_fingerprint,
        "queue_version": item.queue_version,
        "batch_id": item.batch_id,
        "source": source_tag,
        "bucket": item.bucket,
        "track": item.track,
        "category": item.category,
        "difficulty": item.difficulty,
        "kind": "unit_assert",
        "independently_verified": independently_verified,
        "repaired": repaired,
        "train_only": train_only,
        "system": SYSTEM_PROMPT,
        "user": sft_user,
        "context": ctx,
        "tests": tests,
        "pass_marker": UNIT_PASS_MARKER,
        "prompt_hash": prompt_hash,
        "created_utc": now_iso,
    }

    validate_record_lineage_strict(sft_record, require_verification_flags=True)
    validate_record_lineage_strict(rl_record, require_verification_flags=True)

    with dedup_lock:
        r4_hit, r4_reason = r4_index.check_record(sft_record)
        if r4_hit:
            return _fail_record(
                "dedup_dropped_r4_dup",
                reason=f"r4_dup:{r4_reason}",
                repair_attempted=repair_attempted,
                indep_attempted=indep_attempted,
                indep_status=indep_status,
                **_gate_fields(),
            )
        r4_index.add_record(sft_record, label=item.seed_id)

    result_payload: dict[str, Any] = {
        "seed_id": item.seed_id,
        "root_id": item.root_id,
        "family_id": item.family_id,
        "root_fingerprint": item.root_fingerprint,
        "queue_version": item.queue_version,
        "batch_id": item.batch_id,
        "bucket": item.bucket,
        "track": item.track,
        "category": item.category,
        "difficulty": item.difficulty,
        "requested_model": item.model,
        "model": active_model,
        "status": "pass",
        "repaired": repaired,
        "repair_attempted": repair_attempted,
        "independently_verified": independently_verified,
        "indep_attempted": indep_attempted,
        "indep_status": indep_status,
        "train_only": train_only,
        "cost_usd": round(gen_cost + repair_cost + verify_cost, 6),
        "gen_cost_usd": round(gen_cost, 6),
        "repair_cost_usd": round(repair_cost, 6),
        "verify_cost_usd": round(verify_cost, 6),
        "cache_hit_tokens": total_in_hit,
        "cache_miss_tokens": total_in_miss,
        "completion_tokens": total_out,
        "prompt_hash": prompt_hash,
        "sft": sft_record,
        "rl": rl_record,
        "repair_pair": repair_pair,
    }
    result_payload.update(_gate_fields())
    return result_payload


def evaluate_checkpoint_and_build_continuation_report(
    *,
    pilot_reconciled_sft: list[dict[str, Any]],
    new_state: list[dict[str, Any]],
    new_sft: list[dict[str, Any]],
    new_rl: list[dict[str, Any]],
    new_repairs: list[dict[str, Any]],
    stop_reason: str,
    elapsed_min: float,
    incremental_usd_spent: float,
    cumulative_usd_spent: float,
    max_budget_usd: float = 5.00,
    checkpoint_increment_usd: float = 0.50,
    min_net_new_eligible_families: int = 22,
    max_r4_dup_rate: float = 0.10,
    target_per_track: int = 100,
    session_usage: dict[str, Any] | None = None,
    balance_before: dict[str, Any] | None = None,
    balance_after: dict[str, Any] | None = None,
    batch_id: int = 2,
) -> dict[str, Any]:
    """Compute continuation yield, family-level checkpoint gates, and paired diagnostics."""
    for rec in pilot_reconciled_sft + new_sft:
        validate_record_lineage_strict(rec, require_verification_flags=True)

    base_fams = cluster_candidate_families(pilot_reconciled_sft, strict_lineage=True) if pilot_reconciled_sft else []
    base_elig_ids = {f["family_id"] for f in base_fams if f["eligible_for_holdout"]}
    base_elig_by_track = Counter(f["track"] for f in base_fams if f["eligible_for_holdout"])

    combined_sft = list(pilot_reconciled_sft) + list(new_sft)
    comb_fams = cluster_candidate_families(combined_sft, strict_lineage=True) if combined_sft else []
    comb_elig_fams = [f for f in comb_fams if f["eligible_for_holdout"]]
    comb_elig_ids = {f["family_id"] for f in comb_elig_fams}
    comb_elig_by_track = Counter(f["track"] for f in comb_elig_fams)

    # Count changes in eligible totals. A merge can rename or disqualify a prior family.
    net_new_elig_by_track = comb_elig_by_track.copy()
    net_new_elig_by_track.subtract(base_elig_by_track)
    eligible_delta = defaultdict(Counter)
    for sign, families in ((-1, base_fams), (1, comb_elig_fams)):
        for fam in families:
            if not fam["eligible_for_holdout"]:
                continue
            member = fam["members"][0]
            for dim in ("track", "category", "difficulty", "model", "bucket"):
                label = fam.get(dim, member.get(dim, "unknown"))
                if dim == "model":
                    label = member.get("teacher", label)
                eligible_delta[dim][label] += sign

    def _group_stats(dim_name: str, key_fn) -> dict[str, dict[str, Any]]:
        att = Counter()
        ret = Counter()
        ind = Counter()
        rep_att = Counter()
        rep_pass = Counter()
        rej = defaultdict(Counter)
        usd: dict[str, float] = defaultdict(float)
        for r in new_state:
            k = key_fn(r)
            att[k] += 1
            usd[k] += float(r.get("cost_usd", 0.0))
            if r.get("repair_attempted"):
                rep_att[k] += 1
            st = str(r.get("status", "unknown"))
            if st == "pass":
                ret[k] += 1
                if r.get("independently_verified"):
                    ind[k] += 1
                if r.get("repaired"):
                    rep_pass[k] += 1
            else:
                rej[k][st] += 1
        out: dict[str, dict[str, Any]] = {}
        for k in sorted(set(att) | {k for k, delta in eligible_delta[dim_name].items() if delta}):
            ef_cnt = eligible_delta[dim_name][k]
            out[k] = {
                "attempted": att[k],
                "retained": ret[k],
                "retain_rate": round(ret[k] / att[k], 4) if att[k] else 0.0,
                "independently_verified": ind[k],
                "net_new_eligible_families": ef_cnt,
                "repair_attempted": rep_att[k],
                "repaired_passes": rep_pass[k],
                "repair_yield": round(rep_pass[k] / rep_att[k], 4) if rep_att[k] else 0.0,
                "rejection_reasons": dict(rej[k]),
                "usd_spent": round(usd[k], 5),
                "usd_per_retained": round(usd[k] / ret[k], 5) if ret[k] else None,
                "usd_per_eligible_family": round(usd[k] / ef_cnt, 5) if ef_cnt > 0 else None,
            }
        return out

    new_attempted = len(new_state)
    new_r4_dup_drops = sum(1 for r in new_state if r.get("status") == "dedup_dropped_r4_dup")
    new_r4_dup_rate = (new_r4_dup_drops / new_attempted) if new_attempted else 0.0
    net_new_elig_count = len(comb_elig_ids) - len(base_elig_ids)

    ctx_elig_total = comb_elig_by_track.get("context_unit", 0)
    algo_elig_total = comb_elig_by_track.get("algo_unit", 0)
    ctx_deficit = max(0, target_per_track - ctx_elig_total)
    algo_deficit = max(0, target_per_track - algo_elig_total)
    total_deficit = ctx_deficit + algo_deficit
    remaining_dollars = max(0.0, max_budget_usd - cumulative_usd_spent)
    required_elig_per_dollar = (total_deficit / remaining_dollars) if remaining_dollars > 0 else None

    by_track = _group_stats("track", lambda r: str(r.get("track", "unknown")))
    def yield_per_attempt(track: str) -> float | None:
        attempts = by_track.get(track, {}).get("attempted", 0)
        gain = net_new_elig_by_track[track]
        return gain / attempts if attempts and gain > 0 else None

    next_weights = compute_rebalanced_bucket_weights(
        context_eligible_families=ctx_elig_total,
        algo_eligible_families=algo_elig_total,
        context_elig_per_attempt=yield_per_attempt("context_unit"),
        algo_elig_per_attempt=yield_per_attempt("algo_unit"),
        target_per_track=target_per_track,
    )

    # A surplus in one track cannot fill a missing family in the other.
    if batch_id in (3, 4):
        min_net_new_eligible_families = sum(
            max(0, target_per_track - base_elig_by_track[t]) for t in ("algo_unit", "context_unit")
        )
        gate_elig_ok = total_deficit == 0
    else:
        gate_elig_ok = net_new_elig_count >= min_net_new_eligible_families
    gate_dup_ok = new_r4_dup_rate <= max_r4_dup_rate
    checkpoint_passed = gate_elig_ok and gate_dup_ok
    action = "continue_within_cap" if checkpoint_passed else "pause_and_diagnose"

    return {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "report_type": "round4_s2_continuation",
        "batch_id": batch_id,
        "stop_reason": stop_reason,
        "elapsed_min": round(elapsed_min, 2),
        "budget": {
            "incremental_usd_spent": round(incremental_usd_spent, 9),
            "cumulative_usd_spent": round(cumulative_usd_spent, 9),
            "max_budget_usd": max_budget_usd,
            "remaining_usd": round(remaining_dollars, 5),
            "checkpoint_increment_usd": checkpoint_increment_usd,
        },
        "checkpoint_gate": {
            "passed": checkpoint_passed,
            "action": "stop_for_review" if batch_id in (3, 4) else action,
            "target_per_track": target_per_track,
            "net_new_eligible_families": net_new_elig_count,
            "min_net_new_eligible_families": min_net_new_eligible_families,
            "eligible_gate_passed": gate_elig_ok,
            "new_r4_dup_drops": new_r4_dup_drops,
            "new_r4_dup_rate": round(new_r4_dup_rate, 4),
            "max_r4_dup_rate": max_r4_dup_rate,
            "dup_gate_passed": gate_dup_ok,
        },
        "family_totals": {
            "checkpoint_baseline_families": len(base_fams),
            "checkpoint_baseline_eligible": len(base_elig_ids),
            "checkpoint_baseline_eligible_by_track": dict(base_elig_by_track),
            "combined_total_families": len(comb_fams),
            "combined_eligible_families": len(comb_elig_ids),
            "combined_eligible_by_track": dict(comb_elig_by_track),
            "net_new_eligible_by_track": dict(net_new_elig_by_track),
            "remaining_deficit": {
                "context_unit": ctx_deficit,
                "algo_unit": algo_deficit,
                "total": total_deficit,
            },
            "required_eligible_families_per_dollar": (
                round(required_elig_per_dollar, 2) if required_elig_per_dollar is not None else None
            ),
            "recommended_next_bucket_weights": None if batch_id == 4 else next_weights,
        },
        "continuation_summary": {
            "attempted": new_attempted,
            "retained_sft": len(new_sft),
            "retained_rl": len(new_rl),
            "repair_pairs_saved": len(new_repairs),
            "independently_verified": sum(1 for r in new_sft if r.get("independently_verified")),
            "repaired_passes": sum(1 for r in new_sft if r.get("repaired")),
            "state_statuses": dict(Counter(r.get("status", "unknown") for r in new_state)),
        },
        "by_track": by_track,
        "by_bucket": _group_stats("bucket", lambda r: str(r.get("bucket", "unknown"))),
        "by_category": _group_stats("category", lambda r: str(r.get("category", "unknown"))),
        "by_difficulty": _group_stats("difficulty", lambda r: str(r.get("difficulty", "unknown"))),
        "by_model": _group_stats("model", lambda r: str(r.get("model", "unknown"))),
        "session_usage": session_usage or {},
        "balance_before": balance_before or {},
        "balance_after": balance_after or {},
    }


def render_continuation_report_md(report: dict[str, Any]) -> str:
    b = report["budget"]
    g = report["checkpoint_gate"]
    ft = report["family_totals"]
    cs = report["continuation_summary"]
    lines = [
        f"# Round 4 §2 DeepSeek Continuation Report · Batch {report['batch_id']}",
        "",
        f"- **Generated (UTC):** `{report['generated_utc']}`",
        f"- **Stop reason:** `{report['stop_reason']}`",
        f"- Baseline eligible families {ft['checkpoint_baseline_eligible']} · Track deficits to {g['target_per_track']} each "
        f"· Context {ft['remaining_deficit']['context_unit']} · Algorithms {ft['remaining_deficit']['algo_unit']}",
        f"- **Incremental spend:** `${b['incremental_usd_spent']:.4f}` | **Cumulative:** `${b['cumulative_usd_spent']:.4f}` / `${b['max_budget_usd']:.2f}` | **Remaining:** `${b['remaining_usd']:.4f}`",
        f"- **Checkpoint gate:** `{'PASS' if g['passed'] else 'PAUSE & DIAGNOSE'}` — net new eligible families: **{g['net_new_eligible_families']}** (min {g['min_net_new_eligible_families']}), R4 dup rate: **{g['new_r4_dup_rate']*100:.1f}%** (max {g['max_r4_dup_rate']*100:.1f}%)",
        f"- **Combined eligible families:** `{ft['combined_eligible_families']}` (context: `{ft['combined_eligible_by_track'].get('context_unit', 0)}`, algo: `{ft['combined_eligible_by_track'].get('algo_unit', 0)}`) | **Remaining deficit:** `{ft['remaining_deficit']['total']}` | **Required pace:** `{ft['required_eligible_families_per_dollar']} fam/$`",
        "",
        "## Continuation Summary",
        "",
        f"- Attempted: `{cs['attempted']}` | Retained: `{cs['retained_sft']}` | Indep verified: `{cs['independently_verified']}` | Repaired: `{cs['repaired_passes']}`",
        "",
    ]
    for title, section_key in [
        ("By Track", "by_track"),
        ("By Model", "by_model"),
        ("By Difficulty", "by_difficulty"),
        ("By Category", "by_category"),
    ]:
        lines.extend([
            f"## {title}",
            "",
            "| Group | Attempted | Retained | Indep | Net New Elig Fam | Repair Yield | Spend ($) | $/Elig Fam |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for grp, st in report[section_key].items():
            cpe = f"${st['usd_per_eligible_family']:.5f}" if st["usd_per_eligible_family"] is not None else "N/A"
            lines.append(
                f"| {grp} | {st['attempted']} | {st['retained']} | {st['independently_verified']} | "
                f"{st['net_new_eligible_families']} | {st['repair_yield']*100:.1f}% | ${st['usd_spent']:.4f} | {cpe} |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Round 4 §2 DeepSeek targeted Swift generator (off-peak + Docker verified).")
    ap.add_argument("--mode", choices=["continuation", "pilot"], default="continuation")
    ap.add_argument("--batch", type=int, choices=(2, 3, 4), default=2)
    ap.add_argument("--out-dir", type=Path, default=REPO_DIR / "data/synth/round4")
    ap.add_argument("--queue-path", type=Path)
    ap.add_argument("--report-md", type=Path)
    ap.add_argument("--model-pro", default="deepseek-v4-pro")
    ap.add_argument("--model-flash", default="deepseek-flash")
    ap.add_argument("--verifier-model", default="deepseek-flash")
    ap.add_argument("--n-per-bucket", type=int, default=300, help="Pilot-mode seeds per bucket.")
    ap.add_argument("--max-budget-usd", type=float, default=5.00, help="Hard cumulative USD cap (stage1=$5.00).")
    ap.add_argument("--checkpoint-increment-usd", type=float, help="At most $0.50 for Batch 2, $0.20 for Batch 3 or $0.05 for Batch 4, including restarts.")
    ap.add_argument("--pro-incremental-cap-usd", type=float, default=0.0, help="Continuation is Flash-only, must be 0.")
    ap.add_argument("--flash-verify-reserve-usd", type=float, default=0.50, help="Initial Flash USD reserved for independent verification over repairs.")
    ap.add_argument("--no-pro-fallback-to-flash", action="store_true", help="Do not fall back Pro items to Flash when Pro sub-cap is reached.")
    ap.add_argument("--authorize-paid-continuation", action="store_true", help="Batch 2 only.")
    ap.add_argument("--authorize-paid-batch4", action="store_true", help="Separate Batch 4 approval only.")
    ap.add_argument("--authorize-paid-batch3", action="store_true", help="Requires separate explicit user approval for Batch 3.")
    ap.add_argument("--allow-over-5", action="store_true", help="Explicitly allow cumulative cap > $5.00 (requires Astra review).")
    ap.add_argument("--max-repairs", type=int, default=None)
    ap.add_argument("--disable-independent-verify", action="store_true")
    ap.add_argument("--api-workers", type=int, default=6)
    ap.add_argument("--swift-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=202604)
    ap.add_argument("--margin-minutes", type=int, default=5)
    args = ap.parse_args()

    if args.max_budget_usd > 5.00 and not args.allow_over_5:
        raise SystemExit(
            f"ABORT: --max-budget-usd=${args.max_budget_usd:.2f} exceeds Stage 1 $5.00 cap "
            "(pass --allow-over-5 only after Astra 0.5B review)."
        )

    approvals = {2: args.authorize_paid_continuation, 3: args.authorize_paid_batch3,
                 4: args.authorize_paid_batch4}
    if args.mode != "continuation" and (args.batch != 2 or any(approvals.values())):
        raise SystemExit("ABORT: Batch approvals require continuation mode.")
    if args.max_repairs is None:
        args.max_repairs = 0 if args.mode == "continuation" else 1
    if args.mode == "continuation":
        if not approvals[args.batch] or sum(approvals.values()) != 1:
            raise SystemExit(f"ABORT: Batch {args.batch} requires separate approval.")
        if args.checkpoint_increment_usd is None:
            args.checkpoint_increment_usd = {2: 0.50, 3: 0.20, 4: 0.05}[args.batch]
        if args.queue_path is None:
            args.queue_path = args.out_dir / {2: "r4_root_queue.jsonl", 3: BATCH3_QUEUE, 4: BATCH4_QUEUE}[args.batch]
        if args.report_md is None:
            args.report_md = REPO_DIR / f"results/round4_s2_batch{args.batch}_report.md"
        assert_not_pilot_report_path(args.report_md)

    ok_time, time_reason = is_off_peak_utc(margin_minutes=args.margin_minutes)
    print(f"Off-peak gate: {ok_time} — {time_reason}", flush=True)
    if not ok_time:
        raise SystemExit(f"ABORT: Refusing to run during/near peak hours ({time_reason}).")

    print("Docker Swift toolchain:", swift_version(backend="docker"), flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    budget_state_path = args.out_dir / "r4_budget_state.json"
    call_log_path = args.out_dir / "r4_call_log.jsonl"

    if args.mode == "continuation":
        # Only one process may dispatch against this ledger at a time.
        with call_log_path.open("rb") as log:
            fcntl.flock(log, fcntl.LOCK_EX | fcntl.LOCK_NB)
            _run_continuation(args, budget_state_path=budget_state_path, call_log_path=call_log_path)
        return

    state_path = args.out_dir / "r4_raw_state.jsonl"
    sft_path = args.out_dir / "r4_candidates_sft.jsonl"
    rl_path = args.out_dir / "r4_candidates_rl.jsonl"
    repair_path = args.out_dir / "r4_repair_pairs.jsonl"
    report_json_path = args.out_dir / "r4_pilot_report.json"

    # Fail-closed dedup initialization (all 3 public eval files + both v3 corpora + existing R4 tasks)
    public_dedup = HeldOutDedup()
    v3_index = load_prior_v3_index()
    r4_index = CorpusDedupIndex()

    done_ids: set[str] = set()
    prior_usd = 0.0
    if state_path.exists():
        with open(state_path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                done_ids.add(rec["seed_id"])
                prior_usd += float(rec.get("cost_usd", 0.0))
    if sft_path.exists():
        with open(sft_path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                r4_index.add_record(rec, label=str(rec.get("id", "r4_prev")))

    all_specs = build_r4_curriculum(
        args.n_per_bucket,
        seed=args.seed,
        model_pro=args.model_pro,
        model_flash=args.model_flash,
    )
    pending = [s for s in all_specs if s.seed_id not in done_ids]
    print(
        f"Round 4 curriculum: {len(all_specs)} total ({args.n_per_bucket}/bucket), "
        f"{len(pending)} pending | prior_usd=${prior_usd:.4f} | cap=${args.max_budget_usd:.2f}",
        flush=True,
    )

    client = DeepSeekClient(
        max_budget_usd=args.max_budget_usd,
        off_peak_only=True,
        margin_minutes=args.margin_minutes,
        initial_usd_spent=prior_usd,
        budget_state_path=budget_state_path,
    )
    bal_before = client.get_balance()
    print("DeepSeek balance before run:", json.dumps(bal_before), flush=True)

    dedup_lock = threading.Lock()
    write_lock = threading.Lock()
    stop_event = threading.Event()
    stop_reason = "completed"
    t0 = time.time()
    session_counts = Counter()

    def _run_seed(spec: R4SeedSpec) -> dict[str, Any] | None:
        if stop_event.is_set():
            return None
        try:
            return process_one_r4_seed(
                spec,
                client,
                pool,
                public_dedup,
                v3_index,
                r4_index,
                dedup_lock,
                verifier_model=args.verifier_model,
                max_repairs=args.max_repairs,
                enable_independent_verify=not args.disable_independent_verify,
            )
        except (BudgetExceededError, OffPeakViolationError) as e:
            nonlocal stop_reason
            stop_reason = f"{type(e).__name__}: {e}"
            stop_event.set()
            return None
        except Exception as e:
            return {
                "seed_id": spec.seed_id,
                "bucket": spec.bucket,
                "track": spec.track,
                "category": spec.category,
                "difficulty": spec.difficulty,
                "model": spec.model,
                "status": "exception",
                "diag": str(e)[:300],
                "repaired": False,
                "repair_attempted": False,
                "independently_verified": False,
                "indep_attempted": False,
                "cost_usd": 0.0,
            }

    with CompilePool(workers=args.swift_workers) as pool:
        with open(state_path, "a", encoding="utf-8") as sf_state, \
             open(sft_path, "a", encoding="utf-8") as sf_sft, \
             open(rl_path, "a", encoding="utf-8") as sf_rl, \
             open(repair_path, "a", encoding="utf-8") as sf_rep:
            with ThreadPoolExecutor(max_workers=args.api_workers) as ex:
                wave_size = max(args.api_workers * 2, 8)
                for start in range(0, len(pending), wave_size):
                    if stop_event.is_set():
                        break
                    try:
                        client.check_gates()
                    except (BudgetExceededError, OffPeakViolationError) as e:
                        stop_reason = f"{type(e).__name__}: {e}"
                        break

                    wave = pending[start : start + wave_size]
                    futs = [ex.submit(_run_seed, s) for s in wave]
                    for fut in as_completed(futs):
                        res = fut.result()
                        if res is None:
                            continue
                        with write_lock:
                            st = res["status"]
                            session_counts[st] += 1
                            if st == "pass":
                                sf_sft.write(json.dumps(res["sft"], ensure_ascii=False) + "\n")
                                sf_rl.write(json.dumps(res["rl"], ensure_ascii=False) + "\n")
                                sf_sft.flush()
                                sf_rl.flush()
                                if res.get("repaired"):
                                    session_counts["repaired_pass"] += 1
                                if res.get("independently_verified"):
                                    session_counts["indep_pass"] += 1
                                if res.get("repair_pair"):
                                    sf_rep.write(json.dumps(res["repair_pair"], ensure_ascii=False) + "\n")
                                    sf_rep.flush()
                            compact = {k: v for k, v in res.items() if k not in ("sft", "rl", "repair_pair")}
                            sf_state.write(json.dumps(compact, ensure_ascii=False) + "\n")
                            sf_state.flush()

                    elapsed_m = (time.time() - t0) / 60.0
                    done_now = sum(
                        v for k, v in session_counts.items() if k not in ("repaired_pass", "indep_pass")
                    )
                    print(
                        f"[{elapsed_m:5.1f}m] done={done_now}/{len(pending)} | "
                        f"pass={session_counts['pass']} (indep={session_counts['indep_pass']}, "
                        f"repaired={session_counts['repaired_pass']}) | "
                        f"est_usd=${client.usage.usd_spent:.4f}/${args.max_budget_usd:.2f} | "
                        f"calls={client.usage.calls}",
                        flush=True,
                    )

    all_sft = [json.loads(l) for l in open(sft_path, encoding="utf-8") if l.strip()] if sft_path.exists() else []
    all_rl = [json.loads(l) for l in open(rl_path, encoding="utf-8") if l.strip()] if rl_path.exists() else []
    all_state = [json.loads(l) for l in open(state_path, encoding="utf-8") if l.strip()] if state_path.exists() else []
    all_repairs = [json.loads(l) for l in open(repair_path, encoding="utf-8") if l.strip()] if repair_path.exists() else []
    bal_after = client.get_balance()

    report = build_pilot_report(
        all_state,
        all_sft,
        all_rl,
        all_repairs,
        stop_reason=stop_reason,
        elapsed_min=(time.time() - t0) / 60.0,
        max_budget_usd=args.max_budget_usd,
        session_usage=client.usage.to_dict(),
        balance_before=bal_before,
        balance_after=bal_after,
    )
    report_json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_text = render_pilot_report_md(report)
    (args.out_dir / "r4_pilot_report.md").write_text(md_text, encoding="utf-8")
    if args.report_md:
        args.report_md.parent.mkdir(parents=True, exist_ok=True)
        args.report_md.write_text(md_text, encoding="utf-8")

    print("\n================ ROUND 4 §2 PILOT REPORT ================", flush=True)
    print(json.dumps(report["summary"], indent=2), flush=True)


def batch2_spend_cap(batch_start: float, global_cap: float, increment: float) -> float:
    """A restart must never reset the +$0.50 ceiling."""
    if not (0 < increment <= 0.50 and 0 < global_cap <= 5.00 and 0 < batch_start < global_cap):
        raise ValueError("Batch 2 requires a positive increment ≤ $0.50 and cumulative cap ≤ $5.00")
    return min(global_cap, batch_start + increment)


def batch3_spend_cap(batch_start: float, global_cap: float, increment: float) -> float:
    """Anchor to the verified checkpoint, ignoring floating-point accumulation noise."""
    if not (round(batch_start, 9) == 1.826711036 and 0 < increment <= 0.20
            and batch_start < global_cap <= 5.00):
        raise ValueError("Batch 3 requires checkpoint 2, at most +$0.20 and a global cap ≤ $5")
    return min(global_cap, 1.826711036 + increment, 2.026711036)


def batch4_spend_cap(batch_start: float, global_cap: float, increment: float) -> float:
    if not (round(batch_start, 9) == 1.959420986 and 0 < increment <= 0.05
            and batch_start < global_cap <= 5.00):
        raise ValueError("Batch 4 requires checkpoint 3, at most +$0.05 and a global cap ≤ $5")
    return min(global_cap, 1.959420986 + increment, 2.009420986)


# Reserve both Flash calls for every root in a wave. With a 6000-token input
# allowance per request and 2000 + 1600 output tokens this costs at most $0.00396.
BATCH4_ROOT_RESERVE = 0.004


class _Batch4Client(DeepSeekClient):
    def chat(self, *, model, messages, max_tokens, role, **kwargs):
        # Bound input by UTF-8 bytes plus framing. Never retry an ambiguous charge.
        size = sum(len(m["content"].encode("utf-8")) + 128 for m in messages)
        if (model != "deepseek-flash" or size > 6000
                or max_tokens > {"gen": 2000, "indep_verify": 1600}.get(role, 0)):
            raise BudgetExceededError("Outside the reserved Flash request envelope")
        return super().chat(model=model, messages=messages, max_tokens=max_tokens, role=role,
                            retries=1, **kwargs)


def _batch4_complete(rows: list[dict]) -> bool:
    families = cluster_candidate_families(rows, strict_lineage=True)
    counts = Counter(f["track"] for f in families if f["eligible_for_holdout"])
    print(f"Eligible families: algorithms={counts['algo_unit']} context={counts['context_unit']}", flush=True)
    return counts["algo_unit"] >= 100 and counts["context_unit"] >= 100


def _check_batch_calls(state: list[dict], calls: list[dict], checkpoint: dict, ledger: dict, *, batch_id: int = 3) -> None:
    """Reconcile every post-checkpoint charge, including blind checks, before a restart."""
    by_seed = {r["seed_id"]: r for r in state if r["batch_id"] == batch_id}
    roles = set()
    total = checkpoint["usd_spent_exact"]
    for c in calls:
        seed, role = c["seed_id"], c["role"]
        if (seed not in by_seed or c["root_id"] != by_seed[seed]["root_id"]
                or c["model"] != "deepseek-flash" or role not in ("gen", "indep_verify")
                or not c["is_off_peak"] or (seed, role) in roles
                or (role == "indep_verify" and (seed, "gen") not in roles)):
            raise SystemExit(f"ABORT: Unexpected or repeated Batch {batch_id} charge.")
        roles.add((seed, role))
        cost = estimate_cost_usd(c["model"], c["cache_hit_tokens"], c["cache_miss_tokens"],
                                 c["completion_tokens"], is_off_peak=True)
        if round(cost, 8) != c["cost_usd"]:
            raise SystemExit(f"ABORT: Batch {batch_id} logged charge differs from token cost.")
        total += cost
    if any(((seed, "gen") not in roles and r["status"] != "exception")
           or (r["independently_verified"] and (seed, "indep_verify") not in roles)
           for seed, r in by_seed.items()):
        raise SystemExit(f"ABORT: Missing Batch {batch_id} charge.")
    if (ledger["calls"] != checkpoint["calls"] + len(roles)
            or not math.isclose(ledger["usd_spent_exact"], total, rel_tol=0, abs_tol=1e-10)):
        raise SystemExit(f"ABORT: Batch {batch_id} ledger differs from checkpoint and call history.")


def _run_continuation(
    args: argparse.Namespace,
    *,
    budget_state_path: Path,
    call_log_path: Path,
) -> None:
    """Run queue-backed Round 4 §2 continuation with strict pilot preservation & checkpointing."""
    batch_id = args.batch
    if batch_id == 4:
        if not args.authorize_paid_batch4 or args.queue_path != args.out_dir / BATCH4_QUEUE:
            raise SystemExit("ABORT: Batch 4 requires separate authorization and a staged queue.")
        verify_checkpoint3(args.out_dir, resuming=True)
        batch4_queue(args.out_dir)
    elif batch_id == 3:
        if not args.authorize_paid_batch3:
            raise SystemExit("ABORT: Missing separate Batch 3 authorization.")
        if args.queue_path != args.out_dir / BATCH3_QUEUE:
            raise SystemExit("ABORT: Batch 3 requires the staged queue.")
        verify_checkpoint2(args.out_dir, resuming=True)
        batch3_queue(args.out_dir)
    elif batch_id != 2:
        raise SystemExit("ABORT: Unknown continuation batch.")
    assert_not_pilot_report_path(args.report_md)
    pilot_reconciled_sft_path = args.out_dir / "r4_pilot_reconciled_sft.jsonl"
    pilot_roots_path = args.out_dir / "r4_pilot_roots_v1.json"
    if not pilot_reconciled_sft_path.exists() or not pilot_roots_path.exists():
        raise SystemExit(
            "ABORT: Pilot lineage snapshot missing. Run `uv run python data_gen/round4_lineage.py` first."
        )
    if not args.queue_path.exists():
        raise SystemExit(
            f"ABORT: Fresh root queue missing at {args.queue_path}. "
            "Stage the selected batch offline first."
        )

    cont_state_path = args.out_dir / "r4_continuation_state.jsonl"
    cont_sft_path = args.out_dir / "r4_continuation_sft.jsonl"
    cont_rl_path = args.out_dir / "r4_continuation_rl.jsonl"
    cont_repair_path = args.out_dir / "r4_continuation_repairs.jsonl"
    cont_report_json = args.out_dir / f"r4_batch{batch_id}_report.json"
    cont_report_md = args.out_dir / f"r4_batch{batch_id}_report.md"
    if args.report_md and (args.report_md.name != f"round4_s2_batch{batch_id}_report.md"
                           or args.report_md.is_symlink()):
        raise SystemExit("ABORT: Use the selected batch's separate Markdown report filename.")
    if cont_report_json.is_symlink() or cont_report_md.is_symlink():
        raise SystemExit("ABORT: Refusing to write reports through symlinks.")
    if (args.max_repairs or args.disable_independent_verify or args.verifier_model != "deepseek-flash"
            or args.pro_incremental_cap_usd or args.model_flash != "deepseek-flash"):
        raise SystemExit("ABORT: Continuation requires blind Flash verification and zero repairs.")
    if not budget_state_path.is_file() or not call_log_path.is_file():
        raise SystemExit("ABORT: Missing continuation ledger or call log.")

    with pilot_reconciled_sft_path.open(encoding="utf-8") as f:
        pilot_reconciled_sft = [json.loads(line) for line in f if line.strip()]
    for rec in pilot_reconciled_sft:
        validate_record_lineage_strict(rec, require_verification_flags=True)

    history = reconcile_continuation(args.out_dir, args.queue_path)
    baseline = pilot_reconciled_sft + [r for r in history["sft"] if r["batch_id"] < batch_id]
    baseline_eligible = Counter(
        f["track"] for f in cluster_candidate_families(baseline, strict_lineage=True)
        if f["eligible_for_holdout"]
    )
    expected = {2: {"context_unit": 37, "algo_unit": 33}, 3: CHECKPOINT2_ELIGIBLE,
                4: CHECKPOINT3_ELIGIBLE}[batch_id]
    if baseline_eligible != expected:
        raise SystemExit(f"ABORT: Unexpected checkpoint baseline: {baseline_eligible}")
    done = {r["seed_id"] for r in history["state"]}
    with call_log_path.open(encoding="utf-8") as log:
        calls = [json.loads(line) for line in log if line.strip()]
    if any(c["seed_id"] not in done for c in calls if c["status"] == "ok"):
        raise SystemExit("ABORT: Unreconciled billed call. Inspect before resuming.")
    pending = load_pending_queue_items(
        args.queue_path, attempted_seed_ids=done, pilot_roots_path=pilot_roots_path,
    )
    previous_seeds = {r["seed_id"] for r in history["state"] if r["batch_id"] == batch_id}
    batch_size = len(previous_seeds) + len(pending)
    if ((batch_id == 4 and batch_size != 48) or (batch_id == 3 and batch_size != 200) or (batch_id == 2 and batch_size > 500)
            or any(i.batch_id != batch_id or i.queue_version != QUEUE_SCHEMA_VERSION for i in pending)):
        raise SystemExit(f"ABORT: Expected only fresh Batch {batch_id} operations.")

    snapshot = args.out_dir / f"checkpoint{batch_id - 1}_snapshot"
    checkpoint = json.loads((snapshot / "r4_budget_state.json").read_bytes())
    ledger = json.loads(budget_state_path.read_bytes())
    prior_usd = ledger["usd_spent_exact"]
    batch_start = checkpoint["usd_spent_exact"]
    if batch_id in (3, 4):
        offset = len((snapshot / "r4_call_log.jsonl").read_bytes().splitlines())
        new_calls = [c for c in calls[offset:] if c["status"] == "ok"]
        if batch_id == 4 and len(new_calls) != len(calls[offset:]):
            raise SystemExit("ABORT: Inspect failed Batch 4 requests before any further dispatch.")
        _check_batch_calls(history["state"], new_calls, checkpoint, ledger, batch_id=batch_id)
        cap_fn = batch4_spend_cap if batch_id == 4 else batch3_spend_cap
        effective_cap = cap_fn(batch_start, args.max_budget_usd, args.checkpoint_increment_usd)
    else:
        new_calls = [c for c in calls if c["status"] == "ok" and c["seed_id"] in previous_seeds]
        logged_usd = sum(c["cost_usd"] for c in new_calls)
        # The historical call log rounds each cost to eight decimals.
        if (prior_usd < batch_start or ledger["calls"] != checkpoint["calls"] + len(new_calls)
                or abs(prior_usd - batch_start - logged_usd) > 5e-9 * len(new_calls) + 1e-10):
            raise SystemExit("ABORT: Ledger inconsistent with checkpoint or call history.")
        effective_cap = batch2_spend_cap(batch_start, args.max_budget_usd, args.checkpoint_increment_usd)
    if batch_id == 4 and _batch4_complete(pilot_reconciled_sft + history["sft"]):
        print("Targets met. No calls or report changes.")
        return
    if not pending:
        print("Queue exhausted. No calls or report changes.")
        return
    if prior_usd >= effective_cap or (batch_id == 4 and effective_cap - prior_usd < BATCH4_ROOT_RESERVE):
        raise SystemExit(f"ABORT: Batch {batch_id} cap reached.")
    public_dedup = HeldOutDedup()
    v3_index = load_prior_v3_index()
    r4_index = CorpusDedupIndex()
    for rec in pilot_reconciled_sft + history["sft"]:
        r4_index.add_record(rec, label=rec["id"])
    model_caps = {"deepseek-v4-pro": ledger["usage_by_model"]["deepseek-v4-pro"]["usd_spent"]}

    client_cls = _Batch4Client if batch_id == 4 else DeepSeekClient
    client = client_cls(
        max_budget_usd=effective_cap,
        off_peak_only=True,
        margin_minutes=args.margin_minutes,
        initial_usd_spent=prior_usd,
        budget_state_path=budget_state_path,
        model_budget_caps=model_caps,
        call_log_path=call_log_path,
    )
    bal_before = client.get_balance()
    if not bal_before.get("is_available") or not any(
        b["currency"] == "USD" and float(b["total_balance"]) >= effective_cap - prior_usd
        for b in bal_before.get("balance_infos", [])
    ):
        raise SystemExit(f"ABORT: Insufficient verified USD balance for Batch {batch_id}.")
    print(
        f"Round 4 §2 Continuation: pending={len(pending)} | prior_usd=${prior_usd:.4f} | "
        f"run_cap=${effective_cap:.4f} (cumulative_cap=${args.max_budget_usd:.2f}, "
        f"Flash only)",
        flush=True,
    )
    print("DeepSeek balance before run:", json.dumps(bal_before), flush=True)

    dedup_lock = threading.Lock()
    write_lock = threading.Lock()
    stop_event = threading.Event()
    stop_reason = "queue_exhausted" if not pending else "completed"
    t0 = time.time()
    session_counts = Counter()

    def _run_item(item: R4QueueItem) -> dict[str, Any] | None:
        if stop_event.is_set():
            return None
        try:
            return process_one_r4_queue_item(
                item,
                client,
                pool,
                public_dedup,
                v3_index,
                r4_index,
                dedup_lock,
                verifier_model=args.verifier_model,
                model_flash=args.model_flash,
                max_repairs=args.max_repairs,
                enable_independent_verify=not args.disable_independent_verify,
                flash_verify_reserve_usd=args.flash_verify_reserve_usd,
                fallback_pro_to_flash=not args.no_pro_fallback_to_flash,
            )
        except (BudgetExceededError, OffPeakViolationError) as e:
            nonlocal stop_reason
            stop_reason = f"{type(e).__name__}: {e}"
            stop_event.set()
            return None
        except Exception as e:
            if batch_id == 4:
                stop_event.set()
                stop_reason = "exception_review"
            return {
                "seed_id": item.seed_id,
                "root_id": item.root_id,
                "family_id": item.family_id,
                "root_fingerprint": item.root_fingerprint,
                "queue_version": item.queue_version,
                "batch_id": item.batch_id,
                "bucket": item.bucket,
                "track": item.track,
                "category": item.category,
                "difficulty": item.difficulty,
                "requested_model": item.model,
                "model": item.model,
                "status": "exception",
                "diag": str(e)[:300],
                "repaired": False,
                "repair_attempted": False,
                "independently_verified": False,
                "indep_attempted": False,
                "cost_usd": 0.0,
            }

    if pending:
        with CompilePool(workers=args.swift_workers) as pool:
            with open(cont_state_path, "a", encoding="utf-8") as sf_state, \
                 open(cont_sft_path, "a", encoding="utf-8") as sf_sft, \
                 open(cont_rl_path, "a", encoding="utf-8") as sf_rl, \
                 open(cont_repair_path, "a", encoding="utf-8") as sf_rep:
                with ThreadPoolExecutor(max_workers=args.api_workers) as ex:
                    wave_size = max(args.api_workers * 2, 8)
                    start = 0
                    while start < len(pending):
                        if stop_event.is_set():
                            break
                        try:
                            client.check_gates()
                        except (BudgetExceededError, OffPeakViolationError) as e:
                            stop_reason = f"{type(e).__name__}: {e}"
                            break

                        if batch_id == 4:
                            affordable = int(client.remaining_budget_usd() / BATCH4_ROOT_RESERVE)
                            wave_size = min(12, affordable)
                            if not wave_size:
                                stop_reason = "verification_reserve"
                                break
                        wave = pending[start : start + wave_size]
                        start += len(wave)
                        futs = [ex.submit(_run_item, it) for it in wave]
                        for fut in as_completed(futs):
                            res = fut.result()
                            if res is None:
                                continue
                            with write_lock:
                                st = res["status"]
                                session_counts[st] += 1
                                if st == "pass":
                                    sf_sft.write(json.dumps(res["sft"], ensure_ascii=False) + "\n")
                                    sf_rl.write(json.dumps(res["rl"], ensure_ascii=False) + "\n")
                                    sf_sft.flush()
                                    sf_rl.flush()
                                    if res.get("repaired"):
                                        session_counts["repaired_pass"] += 1
                                    if res.get("independently_verified"):
                                        session_counts["indep_pass"] += 1
                                    if res.get("repair_pair"):
                                        sf_rep.write(json.dumps(res["repair_pair"], ensure_ascii=False) + "\n")
                                        sf_rep.flush()
                                compact = {k: v for k, v in res.items() if k not in ("sft", "rl", "repair_pair")}
                                sf_state.write(json.dumps(compact, ensure_ascii=False) + "\n")
                                sf_state.flush()

                        elapsed_m = (time.time() - t0) / 60.0
                        done_now = sum(
                            v for k, v in session_counts.items() if k not in ("repaired_pass", "indep_pass")
                        )
                        print(
                            f"[{elapsed_m:5.1f}m] done={done_now}/{len(pending)} | "
                            f"pass={session_counts['pass']} (indep={session_counts['indep_pass']}, "
                            f"repaired={session_counts['repaired_pass']}) | "
                            f"cum_usd=${client.usage.usd_spent:.4f}/${effective_cap:.4f} | "
                            f"calls={client.usage.calls}",
                            flush=True,
                        )
                        if batch_id == 4:
                            latest = reconcile_continuation(args.out_dir, args.queue_path)
                            if _batch4_complete(pilot_reconciled_sft + latest["sft"]):
                                stop_reason = "track_targets_met"
                                break
                    else:
                        if not stop_event.is_set():
                            stop_reason = "queue_exhausted"

    records = reconcile_continuation(args.out_dir, args.queue_path, save=True)
    batch = {k: [r for r in rows if r["batch_id"] == batch_id] for k, rows in records.items()}
    if batch_id == 4:
        tail = list(map(json.loads, call_log_path.read_bytes().splitlines()[offset:]))
        _check_batch_calls(records["state"], [c for c in tail if c["status"] == "ok"],
                            checkpoint, json.loads(budget_state_path.read_bytes()), batch_id=4)
    bal_after = client.get_balance()

    incremental_usd = client.usage.usd_spent - batch_start
    report = evaluate_checkpoint_and_build_continuation_report(
        batch_id=batch_id,
        pilot_reconciled_sft=baseline,
        new_state=batch["state"],
        new_sft=batch["sft"],
        new_rl=batch["rl"],
        new_repairs=batch["repairs"],
        stop_reason=stop_reason,
        elapsed_min=(time.time() - t0) / 60.0,
        incremental_usd_spent=incremental_usd,
        cumulative_usd_spent=client.usage.usd_spent,
        max_budget_usd=args.max_budget_usd,
        checkpoint_increment_usd=args.checkpoint_increment_usd,
        session_usage=client.usage.to_dict(),
        balance_before=bal_before,
        balance_after=bal_after,
    )
    report["budget"]["batch_start_usd"] = round(batch_start, 9)
    report["budget"]["effective_cap_usd"] = effective_cap
    cont_report_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_text = render_continuation_report_md(report)
    cont_report_md.write_text(md_text, encoding="utf-8")
    if args.report_md:
        args.report_md.parent.mkdir(parents=True, exist_ok=True)
        args.report_md.write_text(md_text, encoding="utf-8")

    print("\n================ ROUND 4 §2 CONTINUATION REPORT ================", flush=True)
    print(json.dumps(report["checkpoint_gate"], indent=2), flush=True)


if __name__ == "__main__":
    main()
