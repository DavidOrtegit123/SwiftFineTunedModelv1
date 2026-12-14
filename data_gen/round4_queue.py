"""Append-only Round 4 root queue. v2 reconstructs historical Batch 1 only.
v3 consumes one curated operation per attempt across all categories and contracts.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

LEGACY_VERSION = "round4.root_queue.v2"
QUEUE_SCHEMA_VERSION = "round4.root_queue.v3"
BATCH2_OPERATIONS = REPO_DIR / "configs/round4_s2_batch2_operations.json"
BATCH3_OPERATIONS = REPO_DIR / "configs/round4_s2_batch3_operations.json"
BATCH3_QUEUE = "r4_batch3_queue.jsonl"
BATCH4_OPERATIONS = REPO_DIR / "configs/round4_s2_batch4_operations.json"
BATCH4_QUEUE = "r4_batch4_queue.jsonl"
BATCH5_OPERATIONS = REPO_DIR / "configs/round4_s2_batch5_operations.json"
BATCH5_QUEUE = "r4_batch5_queue.jsonl"
BATCH5_CATEGORIES = {
    "Parsing, Stacks & Tree Boundaries": 24,
    "Boundary & Edge-Case Arrays/Strings": 24,
    "Graphs, Intervals & Scheduling Boundaries": 12,
    "Numeric, Bitwise & Combinatorial Boundaries": 12,
}
BATCH4_CATEGORIES = {
    "Parsing, Stacks & Tree Boundaries": 20,
    "Boundary & Edge-Case Arrays/Strings": 20,
    "Graphs, Intervals & Scheduling Boundaries": 8,
}
BATCH4_CONTRACT = (
    "Show the exact Swift signature including argument labels. Use small hand-checkable "
    "inputs. Specify validity, bounds, tie rules, deterministic ordering, empty inputs and "
    "invalid input behavior. Silently trace each expected output before writing its assertion. "
    "Avoid extra helper declarations and avoid tuple equality in collections"
)
BATCH3_QUOTAS = {
    "algo_boundaries": 150,
    "ctx_decl_protocols_codable": 27,
    "ctx_idioms_concurrency": 23,
}
BATCH3_CONTRACT = (
    "In ===TASK===, ===CONTEXT=== or ===ENTRYPOINT=== show the exact Swift signatures of "
    "every tested initializer, method, function and observable property, including argument "
    "labels (even _), types, mutability, return types and throws. Declare all tested APIs "
    "in the supplied protocol when applicable. Check each assertion against this visible "
    "interface. Never test hidden helpers or add generic withLock helpers. Specify bounds, "
    "tie rules, deterministic ordering, empty and invalid input behavior"
)
BATCH2_WEIGHTS = {
    "algo_boundaries": 0.37,
    "ctx_decl_protocols_codable": 0.35,
    "ctx_idioms_concurrency": 0.28,
}

DEFAULT_BUCKET_WEIGHTS: dict[str, float] = {
    "algo_boundaries": 0.45,
    "ctx_decl_protocols_codable": 0.30,
    "ctx_idioms_concurrency": 0.25,
}

BUCKET_TO_TRACK: dict[str, str] = {
    "algo_boundaries": "algo_unit",
    "ctx_decl_protocols_codable": "context_unit",
    "ctx_idioms_concurrency": "context_unit",
}

# Category weights within each bucket: favor generics, protocols, collections, Unicode,
# and numeric/array boundaries; keep limited coverage of concurrency, multi-type, and Codable.
DEFAULT_CATEGORY_WEIGHTS: dict[str, dict[str, float]] = {
    "algo_boundaries": {
        "Boundary & Edge-Case Arrays/Strings": 0.32,
        "Numeric, Bitwise & Combinatorial Boundaries": 0.30,
        "Graphs, Intervals & Scheduling Boundaries": 0.20,
        "Parsing, Stacks & Tree Boundaries": 0.18,
    },
    "ctx_decl_protocols_codable": {
        "Generics & Where Constraints": 0.37,
        "Protocols, Associated Types & Scope": 0.37,
        "Foundation & Codable Interop": 0.13,
        "Multi-Type Domain Contexts": 0.13,
    },
    "ctx_idioms_concurrency": {
        "Collections, Slices & Closures": 0.36,
        "Unicode, String.Index & Parsing": 0.36,
        "Optionals, Typed Errors & Value Semantics": 0.18,
        "Deterministic Concurrency & Synchronization": 0.10,
    },
}


@dataclass(frozen=True)
class R4QueueItem:
    seed_id: str
    queue_version: str
    batch_id: int
    bucket: str
    track: str
    category: str
    operation: str
    input_structure: str
    behavioral_contract: str
    root_fingerprint: str
    root_id: str
    family_id: str
    difficulty: str
    model: str
    created_utc: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> R4QueueItem:
        return cls(
            seed_id=str(d["seed_id"]),
            queue_version=str(d["queue_version"]),
            batch_id=int(d["batch_id"]),
            bucket=str(d["bucket"]),
            track=str(d["track"]),
            category=str(d["category"]),
            operation=str(d["operation"]),
            input_structure=str(d["input_structure"]),
            behavioral_contract=str(d["behavioral_contract"]),
            root_fingerprint=str(d["root_fingerprint"]),
            root_id=str(d["root_id"]),
            family_id=str(d["family_id"]),
            difficulty=str(d["difficulty"]),
            model=str(d["model"]),
            created_utc=str(d["created_utc"]),
        )


def _norm_field(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip().lower())


def compute_root_fingerprint(
    *,
    track: str,
    category: str,
    operation: str,
    input_structure: str,
    behavioral_contract: str,
) -> str:
    """Canonical SHA-256 fingerprint of a root's structural identity.

    Depends strictly on `(track, category, operation, input_structure, behavioral_contract)`.
    Renaming display titles, changing difficulty/model, or rewriting prompt prose does NOT
    alter the fingerprint or create a new root.
    """
    payload = "||".join(
        [
            _norm_field(track),
            _norm_field(category),
            _norm_field(operation),
            _norm_field(input_structure),
            _norm_field(behavioral_contract),
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def ids_from_fingerprint(fp: str) -> tuple[str, str]:
    return f"root_{fp[:16]}", f"fam_{fp[:16]}"


# ---------------------------------------------------------------------------
# Historical v2 blueprints, retained for exact Batch 1 reconstruction only.
# Each category provides distinct (operation, input_structure) anchors crossed
# with distinct behavioral/edge-case contracts so every root has a unique
# operation + structure + contract combination (>> 1,200 total fresh roots).
# ---------------------------------------------------------------------------

CATEGORY_BLUEPRINTS: dict[str, dict[str, Any]] = {
    "Boundary & Edge-Case Arrays/Strings": {
        "bucket": "algo_boundaries",
        "anchors": [
            ("longest alternating sign subarray", "array of signed Int values including zeros"),
            ("minimum adjacent swaps to group target elements", "array of Int and target value"),
            ("count subarrays with exact product bound", "array of positive Int and upper product limit"),
            ("rotate matrix ring layers clockwise", "rectangular 2D [[Int]] grid and step count k"),
            ("longest common prefix after single wildcard deletion", "array of ASCII String values"),
            ("compress consecutive duplicates with max run cap", "array of Character and positive cap k"),
            ("find equilibrium index with weighted prefix sums", "array of signed Int weights"),
            ("compute sliding window median as doubled Int", "array of Int and odd/even window size k"),
            ("minimum deletions to make string strictly non-decreasing", "lowercase String of 'a'...'z'"),
            ("deduplicate sorted array keeping at most k copies in-place", "sorted [Int] and max repeat k"),
            ("find first missing positive stride multiple", "unsorted [Int] and positive stride step"),
            ("merge two sorted arrays by alternating block runs", "two sorted [Int] arrays and block width"),
            ("longest mountain plateau subarray length", "array of Int heights"),
            ("rearrange array so no two equal elements are within distance d", "array of Int and distance d"),
            ("shortest prefix to append to form palindrome", "String of lowercase letters"),
            ("count inversion pairs within bounded index distance", "array of Int and max index gap w"),
            ("find maximum gap between consecutive elements in bucketed order", "unsorted [Int]"),
            ("spiral boundary traversal returning corner indices", "2D [[Int]] matrix"),
            ("longest substring with at most k distinct characters", "String and non-negative k"),
            ("subarray with sum closest to target without exceeding", "array of Int and target T"),
        ],
        "contracts": [
            "handle empty, single-element, and all-equal inputs with deterministic nil or 0 fallback",
            "break ties strictly toward the earliest start index and shortest span",
            "handle negative values, Int.min/Int.max adjacent arithmetic without overflow, and zero boundaries",
            "return both the optimal metric and the exact 0-based inclusive (start, end) index bounds",
            "validate invalid parameters (k <= 0 or k > count) by returning nil instead of trapping",
            "preserve exact original relative order for tied elements while operating in O(n log n) or better",
            "handle degenerate single-row/single-column or all-negative inputs without returning spurious 0",
            "support non-contiguous duplicate bursts and return exact count of skipped/dropped elements",
        ],
    },
    "Numeric, Bitwise & Combinatorial Boundaries": {
        "bucket": "algo_boundaries",
        "anchors": [
            ("compute exact integer square root and remainder", "non-negative Int n"),
            ("convert between balanced ternary string and Int", "String of '-', '0', '+' or signed Int"),
            ("find next higher integer with identical popcount", "non-negative Int bitmask"),
            ("compute exact binomial coefficient C(n, k) with overflow guard", "two Int values n and k"),
            ("gray code rank and unrank conversion", "bit-width w and unsigned Int value"),
            ("count set bits across inclusive range [low, high]", "two signed/unsigned Int bounds"),
            ("chinese remainder theorem solver for pairwise coprime moduli", "array of (remainder, modulus) pairs"),
            ("base-b addition with arbitrary base in 2...36", "two uppercase alphanumeric Strings and base b"),
            ("find smallest multiple of k composed only of digits 0 and 1", "positive Int k"),
            ("exact fraction reduction and continued fraction expansion", "signed numerator and denominator Int"),
            ("count integer partitions of n into at most m parts", "non-negative Int n and m"),
            ("compute matrix exponentiation modulo m for linear recurrence", "2x2 [[Int]], exponent e, modulus m"),
            ("bitwise AND across all integers in inclusive range [l, r]", "two non-negative Int bounds"),
            ("find k-th lexicographical subset of size r from 0..<n", "Int n, r, and 0-based rank k"),
            ("sieve prime factorization returning sorted (prime, exponent) pairs", "Int n"),
            ("exact Roman numeral parser and canonicalizer", "String or Int in 1...3999"),
            ("count trailing zeros of n! in arbitrary base b", "non-negative Int n and base b >= 2"),
            ("compute discrete logarithm baby-step giant-step for small prime modulus", "base g, target h, prime p"),
            ("minimal coin change returning exact coin multiset", "sorted positive denominations [Int] and amount"),
            ("encode and decode Lehmer code for permutation array", "permutation [Int] of 0..<n"),
        ],
        "contracts": [
            "return nil on arithmetic overflow using Swift reportingOverflow operators rather than trapping",
            "handle zero, negative inputs, and out-of-range bounds cleanly with deterministic nil/empty output",
            "reject invalid bases, zero/negative moduli, or malformed digit characters by returning nil",
            "verify round-trip invertibility between forward and inverse operations across boundary values",
            "enforce canonical minimal representation with no leading zeros or redundant sign prefixes",
            "break ties lexicographically smallest when multiple valid combinatorial constructions exist",
            "handle n = 0, k = 0, k > n, and identity edge cases according to standard mathematical conventions",
            "guarantee O(log n) or polynomial complexity without floating-point Double precision loss",
        ],
    },
    "Graphs, Intervals & Scheduling Boundaries": {
        "bucket": "algo_boundaries",
        "anchors": [
            ("find all articulation points (cut vertices) in an undirected graph", "node count n and undirected edge list [(Int, Int)]"),
            ("compute minimum spanning tree weight using Kruskal union-find", "node count n and weighted edges [(Int, Int, Int)]"),
            ("detect negative weight cycle reachable from source using Bellman-Ford", "directed weighted edges and source node"),
            ("assign minimum meeting rooms returning room schedule per interval", "array of (start, end) half-open intervals"),
            ("find strongly connected components via Tarjan/Kosaraju", "node count n and directed edge list"),
            ("compute maximum non-overlapping weighted interval sum", "array of (start, end, weight) tuples"),
            ("bipartite 2-coloring verification returning partition groups", "node count n and undirected edges"),
            ("shortest path with at most k intermediate stops", "directed weighted edges, src, dst, maxStops k"),
            ("intersect two sorted disjoint closed interval lists", "two [(Int, Int)] lists"),
            ("compute critical path duration in a weighted task DAG", "task durations [Int] and dependency edges"),
            ("find minimum vertex cover size in a rooted tree", "node count n and tree edge list"),
            ("compute diameter and center nodes of an unweighted tree", "node count n and tree edges"),
            ("subtract a list of forbidden intervals from a target span", "target (Int, Int) and forbidden [(Int, Int)]"),
            ("check Eulerian trail existence and construct lexicographically smallest trail", "directed edges [(Int, Int)]"),
        ],
        "contracts": [
            "handle disconnected components, isolated vertices, self-loops, and parallel edges deterministically",
            "return nil or empty result when graph is cyclic, invalid, or target is unreachable",
            "handle empty graphs (n = 0), single-node graphs, and zero-length intervals cleanly",
            "sort output node indices, component lists, and intervals in canonical ascending order",
            "reject out-of-bounds vertex indices or inverted intervals (start > end) by returning nil",
            "break equal-cost or equal-weight ties strictly by smaller vertex/interval index",
        ],
    },
    "Parsing, Stacks & Tree Boundaries": {
        "bucket": "algo_boundaries",
        "anchors": [
            ("validate and evaluate infix arithmetic with unary minus and parentheses", "expression String with +, -, *, /, ()"),
            ("compute largest rectangle area in a histogram with negative floor guard", "array of Int bar heights"),
            ("reconstruct binary tree from inorder and postorder traversals", "two [Int] traversal arrays"),
            ("find lowest common ancestor in a binary tree encoded as parent array", "parent array [Int] and node pair (u, v)"),
            ("collapse nested filesystem path segments with symlinks and root clamping", "POSIX-like path String"),
            ("evaluate minimal S-expression integer arithmetic (add, mul, let)", "parenthesized String expression"),
            ("compute next greater element in a circular integer array", "array [Int]"),
            ("validate nested XML-like open/close tag stream with self-closing tags", "String of tags and text"),
            ("flatten nested bracketed integer list string into depth-weighted sum", "String like '[1,[2,[3]]]'"),
            ("convert infix expression to reverse Polish notation tokens", "tokenized [String] expression"),
            ("find all duplicate subtrees in a level-order binary tree", "optional level-order [Int?] array"),
            ("compute trapped rainwater between elevation bars with leak gaps", "array of Int heights where -1 denotes drain"),
            ("parse CSV row with quoted commas and doubled quote escapes", "single-line CSV String"),
            ("compute balanced parentheses score with depth multiplier", "String of '(' and ')'"),
        ],
        "contracts": [
            "return nil on unbalanced brackets, empty operands, trailing garbage, or division by zero",
            "handle empty strings, whitespace-only inputs, and deeply nested structures iteratively without recursion overflow",
            "detect duplicate keys/values or mismatched traversal lengths and fail cleanly with nil",
            "handle zero-width tokens, escaped delimiters, and consecutive separators deterministically",
            "preserve exact error-free integer truncation semantics toward zero matching Swift Int division",
            "return canonical serialized output verified across empty, singleton, and skewed tree shapes",
        ],
    },
    "Generics & Where Constraints": {
        "bucket": "ctx_decl_protocols_codable",
        "anchors": [
            ("generic BiMap<Left: Hashable, Right: Hashable>", "supplied protocol BidirectionalLookup and BiMapError enum"),
            ("generic IntervalTree<Bound: Comparable & Strideable, Value>", "supplied struct ClosedSpan<Bound> and OverlapMode enum"),
            ("generic VersionedKVStore<Key: Hashable, Value: Equatable>", "supplied struct CommitID and StoreError enum"),
            ("generic DisjointSet<Element: Hashable>", "supplied protocol EquivalencePartition with union/find/componentSize"),
            ("generic BloomFilter<Element: Hashable>", "supplied protocol DeterministicHasher and FilterMetrics struct"),
            ("generic SortedMultiset<Element: Comparable>", "supplied protocol OrderedBag with rank, select, and rangeCount"),
            ("generic TrieMap<KeyElement: Hashable, Value>", "supplied protocol PrefixStore with longestPrefixMatch and delete"),
            ("generic DependencyGraph<Node: Hashable>", "supplied struct CycleError<Node> and TopologicalOrder protocol"),
            ("generic BoundedLRU<Key: Hashable, Value>", "supplied struct EvictionEvent<Key, Value> and CachePolicy enum"),
            ("generic SparseVector<Index: Hashable & Comparable, Scalar: Numeric>", "supplied protocol AlgebraicVector with dot and saxpy"),
            ("generic RingDeque<Element>", "supplied protocol FixedCapacityDeque and DequeError enum"),
            ("generic MultiIndexMap<Primary: Hashable, Secondary: Hashable, Value>", "supplied protocol DualKeyIndex and IndexConflictError"),
            ("generic HistoryStack<State: Equatable>", "supplied protocol UndoRedoController with maxDepth and coalesce"),
            ("generic RangeAccumulator<Value: AdditiveArithmetic>", "supplied protocol PrefixQuery with pointUpdate and rangeSum"),
            ("generic CoalescingBuffer<Key: Hashable, Delta>", "supplied protocol MergeableDelta and FlushPolicy struct"),
            ("generic RankedLeaderboard<PlayerID: Hashable, Score: Comparable>", "supplied struct RankEntry and TieBreakPolicy enum"),
            ("generic TimeWindowIndex<Key: Hashable, Event>", "supplied protocol TemporalStore with rangeSlice and expireBefore"),
            ("generic OrderedRegistry<ID: Hashable, Entry: Equatable>", "supplied protocol DeterministicRegistry with move and snapshot"),
            ("generic PartitionedCache<Shard: Hashable, Key: Hashable, Value>", "supplied struct ShardQuota and CacheEvictionError"),
            ("generic ImmutableGraph<Vertex: Hashable, Weight: Comparable>", "supplied protocol DirectedWeightedView with neighbors and subgraph"),
            ("generic LazyMemoMatrix<Row: Hashable, Col: Hashable, Cell>", "supplied protocol CellEvaluator with invalidateRow and cacheHits"),
            ("generic BoundedPriorityPool<Ticket: Hashable, Priority: Comparable>", "supplied struct PoolCapacity and enum PoolError"),
        ],
        "contracts": [
            "implement conditional Equatable/Hashable conformances via `where` clauses without redeclaring context symbols",
            "enforce strict capacity bounds, explicit mutating methods, and deterministic eviction/tie-breaking",
            "throw exact supplied typed error cases on missing keys, duplicate collisions, or invalid ranges",
            "support value-semantic copy isolation and snapshot queries without mutating underlying storage",
            "provide generic Sequence/Collection iteration or projection methods preserving deterministic order",
            "handle empty containers, single-element boundary mutations, and idempotent repeated removals cleanly",
            "support batch upsert/remove operations with atomic rollback on first validation error",
        ],
    },
    "Protocols, Associated Types & Scope": {
        "bucket": "ctx_decl_protocols_codable",
        "anchors": [
            ("protocol RetryBackoffStrategy with associatedtype Context", "supplied enum BackoffDecision and struct JitteredPolicy"),
            ("protocol StateMachineSpec with associatedtype State: Hashable and Event", "supplied struct TransitionAudit and MachineError"),
            ("protocol QueryFilter with associatedtype Record", "supplied enum FilterCombinator and struct FilterEngine"),
            ("protocol RateLimiterRule with associatedtype ClientKey: Hashable", "supplied struct QuotaWindow and LimitDecision"),
            ("protocol DiffEncoder with associatedtype Patch", "supplied protocol PatchApplier and enum PatchError"),
            ("protocol MetricSink with associatedtype Sample: Numeric", "supplied struct RollupBucket and protocol MetricExporter"),
            ("protocol RuleEvaluator with associatedtype Fact and Verdict", "supplied struct RulePriority and EvaluationTrace"),
            ("protocol SchemaValidator with associatedtype Document", "supplied struct ValidationIssue and Severity enum"),
            ("protocol PipelineStage with associatedtype Input and Output", "supplied enum StageOutcome and struct StageComposer"),
            ("protocol CacheKeyGenerator with associatedtype Request", "supplied struct CacheNamespace and protocol KeyedStore"),
            ("protocol AccessTokenVerifier with associatedtype Claims", "supplied struct VerificationClock and enum AuthFailure"),
            ("protocol EventRouter with associatedtype Envelope and RouteKey: Hashable", "supplied enum DeliveryMode and struct RouteStats"),
            ("protocol StorageEncoder with associatedtype Encoded", "supplied struct CompressionHeader and enum CodecError"),
            ("protocol FeatureFlagSource with associatedtype FlagKey: Hashable", "supplied struct EvaluationContext and enum FlagValue"),
            ("protocol SchedulerQueue with associatedtype JobID: Hashable", "supplied struct VirtualTimestamp and enum JobState"),
            ("protocol ComparatorPolicy with associatedtype Element", "supplied enum SortDirection and struct MultiKeySorter"),
            ("protocol AuditTrailWriter with associatedtype EventPayload", "supplied struct SequenceNumber and enum AuditError"),
            ("protocol CircuitPolicy with associatedtype ProbeResult", "supplied struct FailureThreshold and enum BreakerDecision"),
            ("protocol PartitionRouter with associatedtype ShardKey: Hashable", "supplied struct ConsistentRingConfig and enum RouteError"),
            ("protocol TransformKernel with associatedtype Source and Target", "supplied struct KernelMetrics and enum TransformError"),
            ("protocol LeaseCoordinator with associatedtype OwnerID: Hashable", "supplied struct LeaseDuration and enum LeaseFailure"),
            ("protocol PolicyMatcher with associatedtype Subject and Action", "supplied struct MatchTrace and enum MatchOutcome"),
        ],
        "contracts": [
            "implement conforming concrete type and generic coordinator without redeclaring any supplied protocol or type",
            "use protocol extension default behaviors alongside explicit typealias/associatedtype witness resolution",
            "enforce deterministic ordering and explicit error propagation across composed protocol witnesses",
            "handle shadowed scope names, nested associated types, and strict Swift 6.4 access-level rules cleanly",
            "support chained/cascading evaluation with short-circuit vs collect-all modes verified by unit tests",
            "preserve pure deterministic state transitions using injected clocks/counters instead of wall-clock Date()",
            "expose summary diagnostics and deterministic tie-breaking across multiple registered protocol witnesses",
        ],
    },
    "Foundation & Codable Interop": {
        "bucket": "ctx_decl_protocols_codable",
        "anchors": [
            ("Codable VersionedEnvelope<Payload: Codable>", "supplied enum EnvelopeVersion and EnvelopeError"),
            ("Codable FlexibleBoolOrIntFlag", "supplied struct FeatureToggleConfig and CodingKeys"),
            ("Foundation Data BinaryTLVCodec", "supplied struct TLVFrame and enum TLVError"),
            ("Codable ISO8601DateIntervalRecord", "supplied struct ScheduleSpan and enum SpanValidationError"),
            ("Codable RedactedAuditPayload", "supplied protocol RedactableField and struct AuditLogEntry"),
            ("Foundation URLComponents SignedQueryCanonicalizer", "supplied struct QueryParam and enum CanonicalizeError"),
            ("Codable LosslessStringNumberMap", "supplied struct MetricThresholds and enum ThresholdError"),
            ("Foundation Data FixedHeaderPacketParser", "supplied struct PacketHeader and enum PacketError"),
            ("Codable TaggedUnionWebhookEvent", "supplied enum WebhookKind and enum WebhookDecodeError"),
            ("Foundation Data ChunkedChecksumReader", "supplied struct ChunkHeader and enum ChecksumError"),
            ("Codable NormalizedCurrencyAmount", "supplied struct CurrencyCode and enum MoneyDecodeError"),
            ("Foundation URLComponents RedirectChainValidator", "supplied struct AllowedHostRule and enum RedirectError"),
        ],
        "contracts": [
            "encode and decode deterministically with JSONEncoder/JSONDecoder using sortedKeys and exact round-trip equality",
            "distinguish missing keys, explicit null values, and wrong-type values with typed decoding/validation errors",
            "handle truncated byte buffers, big-endian/little-endian integers, and out-of-range lengths without crashing",
            "reject invalid semantic fields (negative durations, reversed intervals, unknown required discriminators) cleanly",
        ],
    },
    "Multi-Type Domain Contexts": {
        "bucket": "ctx_decl_protocols_codable",
        "anchors": [
            ("InventoryReservationLedger conforming to StockAllocator", "supplied SKU, WarehouseID, Reservation, AllocationError"),
            ("FeatureRolloutGate conforming to ExperimentRouter", "supplied ExperimentID, BucketRule, UserTrait, RoutingDecision"),
            ("SubscriptionProrationEngine conforming to BillingCalculator", "supplied PlanChange, BillingCycle, InvoiceLine, ProrationError"),
            ("ArtifactRetentionCleaner conforming to GarbageCollector", "supplied ArtifactID, RetentionPolicy, TagPin, CleanupPlan"),
            ("NotificationDigestBatcher conforming to AlertDispatcher", "supplied ChannelID, UserPrefs, QuietHours, DigestBatch"),
            ("IncidentEscalationRouter conforming to OnCallScheduler", "supplied TeamID, RotationSlot, EscalationStep, EscalationError"),
            ("CircuitBreakerRegistry conforming to HealthCoordinator", "supplied ServiceID, FailureWindow, BreakerState, ProbeDecision"),
            ("TenantRateQuotaBroker conforming to AdmissionController", "supplied TenantKey, TierLimit, BurstBucket, AdmissionResult"),
            ("DeploymentCanaryEvaluator conforming to PromotionGate", "supplied ReleaseID, MetricSample, CanaryRule, PromotionVerdict"),
            ("BuildCacheEvictor conforming to ArtifactStore", "supplied Digest, CacheEntry, PinRule, EvictionReport"),
            ("WebhookDeliveryTracker conforming to DispatchLedger", "supplied DeliveryID, EndpointConfig, AttemptOutcome, RetrySchedule"),
            ("LicenseSeatManager conforming to EntitlementService", "supplied OrgID, SeatPool, Assignment, EntitlementError"),
        ],
        "contracts": [
            "implement the supplied service protocol using all pre-existing domain types without redeclaring any of them",
            "handle boundary transitions (exact threshold equality, zero quota, empty pools, expired holds) deterministically",
            "throw exact supplied domain error cases on invalid transitions while leaving internal state uncorrupted on error",
            "produce deterministic audit summaries sorted by canonical domain identifiers",
        ],
    },
    "Collections, Slices & Closures": {
        "bucket": "ctx_idioms_concurrency",
        "anchors": [
            ("RollingWindowStats<T: FloatingPoint>", "supplied struct WindowSummary and enum StatsError operating on ArraySlice<T>"),
            ("StableGroupByPartitioner<Element, Key: Hashable>", "supplied struct GroupBucket<Key, Element> preserving first-seen key order"),
            ("ChunkedStreamMerger<Element: Comparable>", "supplied protocol SortedChunkSource with k-way merge closure"),
            ("PredicateSplitter<Element>", "supplied struct SplitSegment<Element> operating on ArraySlice with non-zero startIndex"),
            ("MemoizedClosureCache<Input: Hashable, Output>", "supplied struct CacheStats wrapping a throwing (Input) throws -> Output closure"),
            ("SlidingPairwiseReducer<Element, Acc>", "supplied enum BoundaryMode and reducer closure (Acc, Element, Element) -> Acc"),
            ("WeightedReservoirSampler<Item>", "supplied closure () -> Double deterministic RNG and struct SampleResult"),
            ("KeyedDiffCollector<Key: Hashable, Value: Equatable>", "supplied struct CollectionDiff<Key, Value> with custom conflict closure"),
            ("BoundedBatchFlusher<Item>", "supplied struct BatchConfig (maxCount, maxCost) and cost closure (Item) -> Int"),
            ("SliceBinarySearcher<Element>", "supplied comparator closure (Element) -> ComparisonResult on non-zero-startIndex ArraySlice"),
            ("TransactionalClosurePipeline<State>", "supplied enum StepResult and array of throwing (inout State) throws -> Void steps"),
            ("FrequencyTopKTracker<Element: Hashable>", "supplied struct FreqItem<Element> and tie-breaker closure"),
            ("SparseMatrixRowScanner<Value>", "supplied struct RowSlice<Value> using lazy filter/map over ArraySlice"),
            ("CoalescingEventQueue<Event>", "supplied merge predicate (Event, Event) -> Event? and flush threshold"),
            ("WindowedPercentileEstimator<T: Comparable>", "supplied struct PercentileQuery operating on non-zero-startIndex ArraySlice<T>"),
            ("SegmentRunEncoder<Element: Equatable>", "supplied struct RunSpan<Element> and predicate closure on ArraySlice"),
            ("OrderedSetDifferenceEngine<Element: Comparable>", "supplied struct DiffChunk<Element> operating on two sorted ArraySlice inputs"),
            ("CallbackRetryQueue<Job>", "supplied struct RetryPolicy and throwing executor closure (Job) throws -> Bool"),
            ("PartitionedPrefixAccumulator<Key: Hashable, Value: AdditiveArithmetic>", "supplied key extractor closure (Element) -> Key over ArraySlice"),
            ("StreamingDeduplicator<Element: Hashable>", "supplied window size k and eviction callback closure (Element) -> Void"),
        ],
        "contracts": [
            "handle non-zero startIndex ArraySlice inputs safely without assuming 0-based indexing",
            "handle empty collections, single-element slices, and throwing closures without leaking partial state",
            "preserve deterministic tie-breaking and first-seen ordering across all closure-driven aggregations",
            "enforce strict bounds checks and return typed errors or nil on invalid window/batch parameters",
            "guarantee zero force-unwraps and O(n) or O(n log k) behavior on large slices",
            "support re-entrant or chained transformations with pure value semantics",
        ],
    },
    "Unicode, String.Index & Parsing": {
        "bucket": "ctx_idioms_concurrency",
        "anchors": [
            ("GraphemeTruncator", "supplied struct TruncationOptions (maxClusters, ellipsis) and TruncationResult"),
            ("IniSectionParser", "supplied struct IniDocument and enum IniParseError"),
            ("SemVerRangeMatcher", "supplied struct SemVer and enum VersionConstraint (~, ^, >=, <)"),
            ("EmojiSafeHighlighter", "supplied struct TextSpan (grapheme offset + length) and enum SpanError"),
            ("KeyValueHeaderParser", "supplied struct HeaderDirective and enum HeaderParseError (HTTP-like params)"),
            ("MarkdownInlineCodeScanner", "supplied struct CodeSpan and enum ScanError handling multi-backtick fences"),
            ("UnicodeColumnAligner", "supplied enum Alignment and struct TableRow aligning by grapheme cluster count"),
            ("GlobPatternMatcher", "supplied enum GlobError supporting *, ?, and [abc] character classes on Characters"),
            ("PathTemplateMatcher", "supplied struct RouteMatch and enum RouteError extracting :param and *wildcard segments"),
            ("EscapedDelimiterTokenizer", "supplied struct TokenizerConfig and enum TokenError with custom escape Character"),
            ("SlugNormalizer", "supplied struct SlugOptions (maxLen, separator) folding combining diacritics safely"),
            ("BalancedDelimiterExtractor", "supplied struct DelimiterPair and enum ExtractError respecting escaped quotes"),
            ("FixedWidthFieldParser", "supplied struct ColumnSpec (grapheme width) and enum FieldParseError"),
            ("DiffHunkHeaderParser", "supplied struct UnifiedHunkHeader (`@@ -a,b +c,d @@`) and enum HunkError"),
            ("GraphemeSearchHighlighter", "supplied struct HighlightMatch (grapheme range) and enum SearchError"),
            ("QuotedKeyPathParser", "supplied struct PathSegment and enum KeyPathError supporting escaped dots"),
            ("MultilineFenceExtractor", "supplied struct FencedBlock (lang, body) and enum FenceError"),
            ("UnicodeWidthPadder", "supplied struct PadSpec (targetClusters, padChar) and enum PadError"),
            ("StructuredTagScanner", "supplied struct TagToken and enum TagScanError parsing `#tag(k=v)`"),
            ("ByteOrderMarkSanitizer", "supplied struct SanitizeReport stripping BOM/zero-width joiner anomalies safely"),
        ],
        "contracts": [
            "index Swift Strings strictly via String.Index and grapheme clusters (never integer offsets into UTF-8 bytes)",
            "handle multi-scalar emoji (flags, ZWJ sequences), combining accents, and empty strings without crashing",
            "return exact typed parse errors with 1-based line/column grapheme positions on malformed syntax",
            "preserve lossless round-trip or canonical formatting across boundary cases (trailing escapes, empty fields)",
            "handle overlapping/adjacent delimiters, zero-length captures, and unicode whitespace deterministically",
            "reject out-of-bounds spans or invalid option values cleanly without traps",
        ],
    },
    "Optionals, Typed Errors & Value Semantics": {
        "bucket": "ctx_idioms_concurrency",
        "anchors": [
            ("ValidatedEmailOrHandle", "supplied enum IdentityError and struct NormalizedIdentity"),
            ("CopyOnWriteRingBuffer<Element: Equatable>", "supplied private storage class pattern and enum BufferError"),
            ("ResultAccumulator<Success, Failure: Error>", "supplied enum AggregationMode (failFast, collectAll) and struct BatchOutcome"),
            ("OptionalPatchApplier<Model>", "supplied enum PatchOp<T> (keep, clear, set(T)) and struct PatchAudit"),
            ("StrictPercentageBudget", "supplied enum BudgetError enforcing basis-points sum == 10_000"),
            ("ImmutableConfigOverlay", "supplied enum ConfigValue and enum MergeError supporting layered fallbacks"),
            ("SafeDateComponentsRange", "supplied struct YearMonthDay and enum CalendarRangeError"),
            ("BoundedCounterStruct", "supplied enum CounterError with clamping vs throwing overflow modes"),
            ("CopyOnWriteSortedArray<Element: Comparable>", "supplied private storage class and enum SortedArrayError"),
            ("TypedPathSegments", "supplied struct CleanPath and enum PathValidationError rejecting traversal"),
            ("ValidatedPortRange", "supplied struct PortSpan and enum PortRangeError enforcing 1...65535"),
            ("ScopedFallbackDictionary<Key: Hashable, Value>", "supplied enum LookupOrigin and enum OverlayError"),
        ],
        "contracts": [
            "preserve pure Swift value semantics (CoW isolation on mutation after copy) verified by mutation tests",
            "avoid force-unwrapping Optionals and propagate exact typed errors with informative context",
            "handle nil vs empty vs explicit-clear states distinctly and deterministically",
            "maintain strict invariants across all initializers and mutating methods even after thrown errors",
        ],
    },
    "Deterministic Concurrency & Synchronization": {
        "bucket": "ctx_idioms_concurrency",
        "anchors": [
            ("LockedMetricsHistogram", "supplied struct HistogramSnapshot using NSLock verified via DispatchQueue.concurrentPerform"),
            ("ThreadSafeTokenBucket", "supplied struct BucketConfig and virtual clock using NSLock under parallel acquire calls"),
            ("SynchronizedIdempotencyStore<Key: Hashable, Result>", "supplied enum DedupOutcome using NSLock under concurrent registrations"),
            ("LockedStateBarrier", "supplied enum PhaseState using NSLock enforcing monotonic state transitions under parallel calls"),
            ("ThreadSafeBatchCollector<Item>", "supplied struct FlushStats using NSLock draining fixed-size batches concurrently"),
            ("ConcurrentLeaseTable<ResourceID: Hashable>", "supplied struct LeaseRecord and virtual clock using NSLock under parallel renew/release"),
            ("LockedRateTracker<Key: Hashable>", "supplied struct RateSnapshot using NSLock verified under DispatchQueue.concurrentPerform"),
            ("SynchronizedJobCounter", "supplied struct CounterDelta using NSLock enforcing non-negative balance under parallel ops"),
        ],
        "contracts": [
            "protect all shared mutable state with NSLock using defer unlock so thrown errors never deadlock",
            "produce 100% deterministic aggregate invariants verified under DispatchQueue.concurrentPerform",
            "avoid wall-clock sleep/Date() flakiness by using injected virtual timestamps or monotonic counters",
            "guarantee zero re-entrant lock deadlocks by copying snapshots before invoking external callbacks",
        ],
    },
}


def load_pilot_excluded_roots(pilot_roots_path: Path | None = None) -> tuple[set[str], set[str], list[str]]:
    """Load all 104 attempted pilot roots to guarantee strict exclusion from the fresh queue."""
    path = pilot_roots_path or (REPO_DIR / "data/synth/round4/r4_pilot_roots_v1.json")
    if not path.exists():
        raise FileNotFoundError(
            f"Required pilot roots exclusion file missing: {path}. Run data_gen/round4_lineage.py first."
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    roots = payload.get("roots") or []
    fps = {str(r["root_fingerprint"]) for r in roots if r.get("root_fingerprint")}
    rids = {str(r["root_id"]) for r in roots if r.get("root_id")}
    topics = [_norm_field(str(r.get("topic") or "")) for r in roots if r.get("topic")]
    if not (len(roots) == len(fps) == len(rids) == len(set(topics)) == 104):
        raise ValueError("Incomplete or duplicate pilot exclusion catalog")
    return fps, rids, topics


def operation_key(operation: str) -> str:
    """Ban repeats even when only case, punctuation, whitespace or contract changes."""
    key = re.sub(r"[\W_]+", "", operation.casefold())
    if not key:
        raise ValueError("Empty operation")
    return key


def _catalog_entries(path: Path, used: set[str], *, batch3: bool) -> dict[str, list[tuple[str, str, str]]]:
    catalog = json.loads(path.read_text(encoding="utf-8"))
    batch4 = path == BATCH4_OPERATIONS
    batch5 = path == BATCH5_OPERATIONS
    if batch4 or batch5:
        counts = {cat: sum(map(len, groups.values())) for cat, groups in catalog.items()}
        if counts != (BATCH5_CATEGORIES if batch5 else BATCH4_CATEGORIES):
            raise ValueError("Incorrect algorithm catalog counts")
    elif set(catalog) != set(CATEGORY_BLUEPRINTS):
        raise ValueError("Expected the 12 Round 4 categories")
    entries = defaultdict(list)
    for category, groups in catalog.items():
        for structure, operations in groups.items():
            if not structure.strip() or not isinstance(operations, list):
                raise ValueError(f"Invalid operation group in {category}")
            for operation in operations:
                key = operation_key(operation)
                if key in used:
                    if batch3 or batch4 or batch5:
                        raise ValueError(f"Repeated catalog operation: {operation}")
                    continue
                used.add(key)
                contract = (
                    "Specify exact signatures, initialization and result semantics. Test a normal case, "
                    "a boundary and invalid input where applicable. Use deterministic ordering, explicit "
                    "tie rules and small safe bounds. Avoid unstated helper APIs."
                )
                if batch5:
                    contract = BATCH4_CONTRACT + (
                        ". Give explicit numeric and input domains and error precedence. "
                        "Keep one function with a simple Equatable return. Use tiny test cases. "
                        "Check the full input before returning success if validation is required. "
                        "Use tight safe bounds and specify zero-based indexing where appropriate"
                    )
                elif batch4:
                    contract = BATCH4_CONTRACT
                elif batch3:
                    contract = BATCH3_CONTRACT
                entries[category].append((operation, structure, contract))
    if batch3 and (len(entries) != 12 or sum(map(len, entries.values())) != 200):
        raise ValueError("Batch 3 requires exactly 200 operations across all 12 categories")
    return entries


def _largest_remainder(weights: dict[str, float], total: int) -> dict[str, int]:
    if total <= 0 or not weights:
        return {k: 0 for k in weights}
    wsum = sum(max(0.0, v) for v in weights.values()) or 1.0
    exact = {k: (max(0.0, v) / wsum) * total for k, v in weights.items()}
    alloc = {k: int(exact[k]) for k in weights}
    rem = total - sum(alloc.values())
    if rem > 0:
        order = sorted(weights.keys(), key=lambda k: (-(exact[k] - alloc[k]), k))
        for k in order[:rem]:
            alloc[k] += 1
    return alloc


def _load_existing_queue(queue_path: Path) -> list[R4QueueItem]:
    if not queue_path.exists():
        return []
    items: list[R4QueueItem] = []
    with open(queue_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(R4QueueItem.from_dict(json.loads(line)))
    return items


def _assign_models_and_difficulties(
    candidates: list[dict[str, Any]],
    *,
    rng: random.Random,
    model_pro: str = "deepseek-v4-pro",
    model_flash: str = "deepseek-flash",
) -> list[dict[str, Any]]:
    """Assign difficulties and models per Astra's brief:
    - Flash for all algo tasks and all medium tasks.
    - Hard supplied-context roots randomized 50/50 within (category, difficulty='hard') across Pro & Flash.
    """
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in candidates:
        by_cat[c["category"]].append(c)

    for cat, rows in sorted(by_cat.items()):
        n = len(rows)
        if not rows:
            continue
        bucket = rows[0]["bucket"]
        # Assign ~60% medium, ~40% hard (context) or ~65% medium, ~35% hard (algo)
        hard_frac = 0.35 if bucket == "algo_boundaries" else 0.40
        n_hard = max(1, int(round(n * hard_frac))) if n >= 2 else 0
        indices = list(range(n))
        rng.shuffle(indices)
        hard_idx_set = set(indices[:n_hard])

        hard_context_rows: list[dict[str, Any]] = []
        for idx, row in enumerate(rows):
            row["difficulty"] = "hard" if idx in hard_idx_set else "medium"
            if bucket == "algo_boundaries" or row["difficulty"] != "hard":
                row["model"] = model_flash
            else:
                hard_context_rows.append(row)

        # Randomize comparable hard supplied-context roots 50/50 across Pro and Flash within category
        if hard_context_rows:
            rng.shuffle(hard_context_rows)
            for pos, row in enumerate(hard_context_rows):
                row["model"] = model_pro if (pos % 2 == 0) else model_flash

    return candidates


def _weighted_interleave(
    by_bucket: dict[str, list[dict[str, Any]]],
    bucket_weights: dict[str, float],
) -> list[dict[str, Any]]:
    """Deterministically interleave buckets according to target weights (45/30/25)."""
    queues = {b: list(rows) for b, rows in by_bucket.items() if rows}
    if not queues:
        return []
    total = sum(len(q) for q in queues.values())
    taken: dict[str, int] = {b: 0 for b in queues}
    out: list[dict[str, Any]] = []
    for step in range(1, total + 1):
        avail = [b for b, q in queues.items() if q]
        # Pick bucket with largest positive deficit (target_share * step - taken[b])
        best = max(
            avail,
            key=lambda b: (bucket_weights.get(b, 0.0) * step - taken[b], len(queues[b]), b),
        )
        out.append(queues[best].pop(0))
        taken[best] += 1
    return out


def _build_queue_items(
    queue_path: Path,
    *,
    batch_size: int = 500,
    seed: int = 20260402,
    bucket_weights: dict[str, float] | None = None,
    category_weights: dict[str, dict[str, float]] | None = None,
    pilot_roots_path: Path | None = None,
    model_pro: str = "deepseek-v4-pro",
    model_flash: str = "deepseek-flash",
    operations_path: Path = BATCH2_OPERATIONS,
    reconstruct_batch1: bool = False,
) -> list[R4QueueItem]:
    """Build the next batch without mutating the historical queue."""
    if batch_size <= 0:
        raise ValueError("Batch size must be positive")
    defaults = DEFAULT_BUCKET_WEIGHTS if reconstruct_batch1 else BATCH2_WEIGHTS
    b_weights = dict(bucket_weights or defaults)
    c_weights = category_weights or DEFAULT_CATEGORY_WEIGHTS

    existing = _load_existing_queue(queue_path)
    existing_fps = {item.root_fingerprint for item in existing}
    existing_rids = {item.root_id for item in existing}
    next_batch_id = (max((item.batch_id for item in existing), default=0)) + 1
    next_seq = len(existing) + 1

    pilot_fps, pilot_rids, pilot_topics = load_pilot_excluded_roots(pilot_roots_path)
    pilot_topic_set = set(pilot_topics)
    if reconstruct_batch1 and existing:
        raise ValueError("Historical reconstruction requires an empty queue")
    if not reconstruct_batch1:
        used = {operation_key(topic) for topic in pilot_topics}
        used.update(operation_key(item.operation) for item in existing)
        catalog = _catalog_entries(operations_path, used, batch3=operations_path == BATCH3_OPERATIONS)
        model_pro = model_flash = "deepseek-flash"
    version = LEGACY_VERSION if reconstruct_batch1 else QUEUE_SCHEMA_VERSION

    rng = random.Random(seed + next_batch_id * 1009)

    bucket_quotas = _largest_remainder(b_weights, batch_size)
    selected_by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for bucket in sorted(bucket_quotas.keys()):
        b_quota = bucket_quotas[bucket]
        if b_quota <= 0:
            continue
        cat_w = c_weights[bucket]
        cat_quotas = _largest_remainder(cat_w, b_quota)
        track = BUCKET_TO_TRACK[bucket]

        # Build unused candidate pool per category
        unused_by_cat: dict[str, list[dict[str, Any]]] = {}
        for cat in sorted(cat_w.keys()):
            bp = CATEGORY_BLUEPRINTS[cat]
            pool: list[dict[str, Any]] = []
            triples = (
                [(op, struct, contract) for op, struct in bp["anchors"] for contract in bp["contracts"]]
                if reconstruct_batch1 else catalog[cat]
            )
            for op, struct, contract in triples:
                fp = compute_root_fingerprint(
                    track=track,
                    category=cat,
                    operation=op,
                    input_structure=struct,
                    behavioral_contract=contract,
                )
                rid, fid = ids_from_fingerprint(fp)
                if fp in existing_fps or rid in existing_rids or fp in pilot_fps or rid in pilot_rids:
                    continue
                # Extra guard against any exact normalized operation match to pilot topics
                if _norm_field(op) in pilot_topic_set:
                    continue
                pool.append(
                    {
                        "bucket": bucket,
                        "track": track,
                        "category": cat,
                        "operation": op,
                        "input_structure": struct,
                        "behavioral_contract": contract,
                        "root_fingerprint": fp,
                        "root_id": rid,
                        "family_id": fid,
                    }
                )
            rng.shuffle(pool)
            unused_by_cat[cat] = pool

        # Allocate per-category quota, spilling shortfall to sibling categories in the same bucket if needed
        bucket_rows: list[dict[str, Any]] = []
        shortfall = 0
        for cat in sorted(cat_quotas.keys()):
            q = cat_quotas[cat]
            take = min(q, len(unused_by_cat[cat]))
            bucket_rows.extend(unused_by_cat[cat][:take])
            unused_by_cat[cat] = unused_by_cat[cat][take:]
            shortfall += q - take

        if shortfall > 0:
            leftovers = [r for cat in sorted(unused_by_cat.keys()) for r in unused_by_cat[cat]]
            rng.shuffle(leftovers)
            if len(leftovers) < shortfall:
                raise RuntimeError(
                    f"Insufficient fresh roots in bucket '{bucket}': needed {b_quota}, "
                    f"available {len(bucket_rows) + len(leftovers)}"
                )
            bucket_rows.extend(leftovers[:shortfall])

        _assign_models_and_difficulties(
            bucket_rows, rng=rng, model_pro=model_pro, model_flash=model_flash
        )
        rng.shuffle(bucket_rows)
        selected_by_bucket[bucket] = bucket_rows

    interleaved = _weighted_interleave(selected_by_bucket, b_weights)
    if len(interleaved) != batch_size:
        raise RuntimeError(f"Expected {batch_size} roots, built {len(interleaved)}")

    now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
    new_items: list[R4QueueItem] = []
    for offset, row in enumerate(interleaved):
        seq = next_seq + offset
        item = R4QueueItem(
            seed_id=f"r4_q2_{seq:06d}",
            queue_version=version,
            batch_id=next_batch_id,
            bucket=row["bucket"],
            track=row["track"],
            category=row["category"],
            operation=row["operation"],
            input_structure=row["input_structure"],
            behavioral_contract=row["behavioral_contract"],
            root_fingerprint=row["root_fingerprint"],
            root_id=row["root_id"],
            family_id=row["family_id"],
            difficulty=row["difficulty"],
            model=row["model"],
            created_utc=now_iso,
        )
        new_items.append(item)

    return new_items


def expand_root_queue(queue_path: Path, **options: Any) -> dict[str, Any]:
    """Append roots for historical batches. Batch 3 has its own staged queue."""
    if options.get("operations_path") in (BATCH3_OPERATIONS, BATCH4_OPERATIONS, BATCH5_OPERATIONS) or queue_path.name in (BATCH3_QUEUE, BATCH4_QUEUE, BATCH5_QUEUE):
        raise ValueError("Use separate staging to preserve the exhausted queue")
    new_items = _build_queue_items(queue_path, **options)
    queue_path.parent.mkdir(parents=True, exist_ok=True)
    with open(queue_path, "a", encoding="utf-8") as f:
        for item in new_items:
            f.write(json.dumps(item.to_dict(), ensure_ascii=False) + "\n")

    return _queue_summary(queue_path, new_items)


def _queue_summary(queue_path: Path, new_items: list[R4QueueItem]) -> dict[str, Any]:
    return {
        "queue_path": str(queue_path),
        "queue_version": new_items[0].queue_version,
        "batch_id": new_items[0].batch_id,
        "added_roots": len(new_items),
        "total_queue_roots": len(_load_existing_queue(queue_path)),
        "by_bucket": dict(Counter(i.bucket for i in new_items)),
        "by_track": dict(Counter(i.track for i in new_items)),
        "by_category": dict(Counter(i.category for i in new_items)),
        "by_model": dict(Counter(i.model for i in new_items)),
        "by_difficulty": dict(Counter(i.difficulty for i in new_items)),
    }


def batch3_queue(base: Path, *, stage: bool = False) -> dict[str, Any]:
    """Stage once or validate the complete ordered queue against the frozen prefix and catalog."""
    prefix = base / "checkpoint2_snapshot/r4_root_queue.jsonl"
    path = base / BATCH3_QUEUE
    expected = _build_queue_items(
        prefix, batch_size=200, operations_path=BATCH3_OPERATIONS,
        bucket_weights={k: n / 200 for k, n in BATCH3_QUOTAS.items()},
        pilot_roots_path=base / "r4_pilot_roots_v1.json",
    )
    if expected[0].batch_id != 3 or Counter(i.bucket for i in expected) != BATCH3_QUOTAS:
        raise ValueError("Unexpected Batch 3 allocation")
    return _stage_queue(path, prefix, expected, 1000, stage)


def batch4_queue(base: Path, *, stage: bool = False) -> dict[str, Any]:
    prefix = base / "checkpoint3_snapshot" / BATCH3_QUEUE
    expected = _build_queue_items(
        prefix, batch_size=48, operations_path=BATCH4_OPERATIONS,
        bucket_weights={"algo_boundaries": 1.0},
        category_weights={"algo_boundaries": BATCH4_CATEGORIES},
        pilot_roots_path=base / "r4_pilot_roots_v1.json",
    )
    if (any(i.batch_id != 4 or i.track != "algo_unit" or i.model != "deepseek-flash" for i in expected)
            or Counter(i.category for i in expected) != BATCH4_CATEGORIES):
        raise ValueError("Unexpected Batch 4 allocation")
    return _stage_queue(base / BATCH4_QUEUE, prefix, expected, 1200, stage)


def batch5_queue(base: Path, *, stage: bool = False) -> dict[str, Any]:
    prefix = base / "checkpoint4_snapshot" / BATCH4_QUEUE
    expected = _build_queue_items(
        prefix, batch_size=72, operations_path=BATCH5_OPERATIONS,
        bucket_weights={"algo_boundaries": 1.0},
        category_weights={"algo_boundaries": BATCH5_CATEGORIES},
        pilot_roots_path=base / "r4_pilot_roots_v1.json",
    )
    if (any(i.batch_id != 5 or i.track != "algo_unit" or i.model != "deepseek-flash" for i in expected)
            or Counter(i.category for i in expected) != BATCH5_CATEGORIES):
        raise ValueError("Unexpected Batch 5 allocation")
    return _stage_queue(base / BATCH5_QUEUE, prefix, expected, 1248, stage)


def _stage_queue(path: Path, prefix: Path, expected: list[R4QueueItem], offset: int, stage: bool) -> dict:
    if path.is_symlink():
        raise ValueError("Refusing staged queue symlink")
    original = prefix.read_bytes()
    if stage and not path.exists():
        tail = "".join(json.dumps(i.to_dict(), ensure_ascii=False) + "\n" for i in expected)
        with path.open("xb") as out:
            out.write(original + tail.encode())
    rows = _load_existing_queue(path)
    if (not path.read_bytes().startswith(original) or len(rows) != offset + len(expected)
            or len({i.seed_id for i in rows}) != len(rows)
            or len({i.root_id for i in rows}) != len(rows)
            or any(i != replace(e, created_utc=i.created_utc) for i, e in zip(rows[offset:], expected))):
        raise ValueError(f"Staged Batch {expected[0].batch_id} queue differs from the checkpoint or catalog")
    return _queue_summary(path, rows[offset:])


def load_pending_queue_items(
    queue_path: Path,
    *,
    attempted_seed_ids: set[str] | None = None,
    attempted_root_ids: set[str] | None = None,
    attempted_fingerprints: set[str] | None = None,
    pilot_roots_path: Path | None = None,
) -> list[R4QueueItem]:
    """Load unattempted queue items without replacement; never wraps or recycles on exhaustion."""
    items = _load_existing_queue(queue_path)
    done_seeds = set(attempted_seed_ids or ())
    done_roots = set(attempted_root_ids or ())
    done_fps = set(attempted_fingerprints or ())

    p_fps, p_rids, topics = load_pilot_excluded_roots(pilot_roots_path)
    done_fps.update(p_fps)
    done_roots.update(p_rids)
    used = {operation_key(t) for t in topics}
    used.update(operation_key(i.operation) for i in items if i.queue_version == LEGACY_VERSION)
    for item in items:
        if item.queue_version == LEGACY_VERSION and item.batch_id == 1:
            continue
        key = operation_key(item.operation)
        fp = compute_root_fingerprint(
            track=item.track, category=item.category, operation=item.operation,
            input_structure=item.input_structure, behavioral_contract=item.behavioral_contract,
        )
        if (item.queue_version != QUEUE_SCHEMA_VERSION or key in used
                or item.model != "deepseek-flash" or item.root_fingerprint != fp
                or ids_from_fingerprint(fp) != (item.root_id, item.family_id)):
            raise ValueError(f"Invalid or repeated queue operation at {item.seed_id}")
        used.add(key)

    pending: list[R4QueueItem] = []
    seen_roots_in_queue: set[str] = set()
    for item in items:
        if (
            item.seed_id in done_seeds
            or item.root_id in done_roots
            or item.root_fingerprint in done_fps
            or item.root_id in seen_roots_in_queue
        ):
            continue
        seen_roots_in_queue.add(item.root_id)
        pending.append(item)
    return pending


def compute_rebalanced_bucket_weights(
    *,
    context_eligible_families: int,
    algo_eligible_families: int,
    context_elig_per_attempt: float | None = None,
    algo_elig_per_attempt: float | None = None,
    target_per_track: int = 100,
) -> dict[str, float]:
    """Rebalance bucket weights toward the short track by eligible families per attempt.

    Aim: reach 100 context + 100 algorithm eligible families (for 100 dev / 100 sealed at 50/50),
    then emphasize context (75% context / 25% algo) for training once holdout targets are met.
    """
    ctx_deficit = max(0, target_per_track - context_eligible_families)
    algo_deficit = max(0, target_per_track - algo_eligible_families)

    if ctx_deficit == 0 and algo_deficit == 0:
        # Holdout targets met -> emphasize context for training
        return {
            "algo_boundaries": 0.25,
            "ctx_decl_protocols_codable": 0.45,
            "ctx_idioms_concurrency": 0.30,
        }

    # Estimate attempts needed per track; default to equal yield if rate unknown
    ctx_rate = context_elig_per_attempt or 13 / 219
    algo_rate = algo_elig_per_attempt or 24 / 225

    ctx_need = ctx_deficit / ctx_rate
    algo_need = algo_deficit / algo_rate
    total_need = ctx_need + algo_need
    if total_need <= 0:
        return dict(DEFAULT_BUCKET_WEIGHTS)

    # Clamp track shares to [0.15, 0.75] so all 12 categories stay represented
    algo_share = min(0.75, max(0.15, algo_need / total_need))
    ctx_share = 1.0 - algo_share
    # Split context share 30:25 (~54.5% / 45.5%) between decl/protocols/Codable and idioms/concurrency
    b1_share = round(ctx_share * (30.0 / 55.0), 4)
    b2_share = round(ctx_share - b1_share, 4)
    algo_share = round(1.0 - b1_share - b2_share, 4)
    return {
        "algo_boundaries": algo_share,
        "ctx_decl_protocols_codable": b1_share,
        "ctx_idioms_concurrency": b2_share,
    }


def build_queue_user_prompt(item: R4QueueItem) -> str:
    """Build the Swift task synthesis prompt from a structured fresh root."""
    if item.track == "context_unit":
        return (
            f"Create a {item.difficulty}-difficulty Swift task in category '{item.category}'.\n"
            f"Operation: {item.operation}.\n"
            f"Supplied declarations / input structure: {item.input_structure}.\n"
            f"Behavioral contract & edge cases: {item.behavioral_contract}.\n"
            "Requirements: provide concrete pre-existing protocols/types in ===CONTEXT===, "
            "implement the conforming type in ===SOLUTION=== without redeclaring ANY symbol from ===CONTEXT===, "
            "and write 6-10 100% deterministic unit assertions in ===TESTS=== covering happy paths, boundaries, and errors."
        )
    return (
        f"Create a {item.difficulty}-difficulty algorithmic Swift function task in category '{item.category}'.\n"
        f"Operation: {item.operation}.\n"
        f"Input structure: {item.input_structure}.\n"
        f"Behavioral contract & edge cases: {item.behavioral_contract}.\n"
        "Requirements: ===CONTEXT=== must be `NONE`, use a crisp distinctive Swift function name, "
        "and include at least 8 mathematically verified deterministic `assert(...)` statements covering corner cases."
    )


if __name__ == "__main__":
    from data_gen.round4_lineage import prepare_batch2, prepare_batch3, prepare_batch4

    parser = argparse.ArgumentParser(description="Stage a Round 4 queue offline")
    parser.add_argument("--batch", choices=(2, 3, 4), type=int, required=True)
    prepare = {2: prepare_batch2, 3: prepare_batch3, 4: prepare_batch4}[parser.parse_args().batch]
    print(json.dumps(prepare(REPO_DIR / "data/synth/round4"), indent=2))
