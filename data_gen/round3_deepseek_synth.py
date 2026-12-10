"""Round 3 Targeted Swift Data Generator via DeepSeek API + Docker Swift 6.4 Sandbox.

Generates high-signal, unit-test-verified Swift tasks for SFT v3 and balanced GRPO v3:
  - Track A (`context_unit`): SwiftEval-style context-given tasks (protocols, generics,
    indirect enums, Codable, @propertyWrapper, Error/throws, String.Index, concurrency,
    extensions, domain mini-systems) with strict anti-redeclaration verification.
  - Track B (`algo_unit`): Medium/hard algorithmic & Swift-typing function tasks with
    rigorous edge-case unit tests to push HumanEval-Swift past 1.5B/1.7B baselines.

Safety & provenance guarantees:
  - Strictly off-peak UTC only (Mon-Fri 01:00-04:00 & 06:00-10:00 UTC blocked with margin).
  - Hard USD budget cap tracked live from DeepSeek response token usage.
  - Zero held-out overlap enforced via `data_gen.dedup.HeldOutDedup`.
  - All generated Swift compiles and runs EXCLUSIVELY inside the disposable Docker
    `swift:6.4` sandbox (`eval/sandbox.py`, never on host macOS).
  - Crash-safe incremental JSONL persistence & resume.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from data_gen.dedup import HeldOutDedup
from data_gen.deepseek_client import (
    BudgetExceededError,
    DeepSeekClient,
    OffPeakViolationError,
    is_off_peak_utc,
)
from eval.benchmarks import SYSTEM_PROMPT, extract_code
from eval.sandbox import CompilePool, cleanup_job, run_binary, swift_version
from scripts.colab_phase1_data import UNIT_PASS_MARKER, assemble_unit_test_swift
from scripts.colab_round2_data import format_context_prompt, has_redeclaration

FLAGS_SWIFT5 = ("-swift-version", "5", "-Onone")

BANNED_FRAMEWORKS = (
    "SwiftUI",
    "UIKit",
    "AppKit",
    "Combine",
    "XCTest",
    "CoreData",
    "CoreGraphics",
    "CoreFoundation",
    "Metal",
    "Darwin",
    "os.log",
    "OSLog",
)

SEC_TASK_RE = re.compile(r"===TASK===\s*(.*?)\s*===CONTEXT===", re.S)
SEC_CTX_RE = re.compile(r"===CONTEXT===\s*(.*?)\s*===ENTRYPOINT===", re.S)
SEC_ENTRY_RE = re.compile(r"===ENTRYPOINT===\s*(.*?)\s*===SOLUTION===", re.S)
SEC_SOL_RE = re.compile(r"===SOLUTION===\s*(.*?)\s*===TESTS===", re.S)
SEC_TESTS_RE = re.compile(r"===TESTS===\s*(.*)", re.S)

TRIVIAL_ASSERT_RE = re.compile(r"assert\s*\(\s*true\s*(?:,|\))", re.I)

# Shared system prompts kept IDENTICAL across every call in a track to maximize DeepSeek prefix caching!
TRACK_A_SYSTEM_PROMPT = """You are a principal Swift 6.4 engineer creating self-contained, compiler-verified Swift programming problems for Linux Foundation (`swiftc -swift-version 5 -Onone`).

STRICT REQUIREMENTS:
1. Linux Foundation ONLY: use only Swift standard library and `Foundation` (already imported by the harness). NEVER import or mention UIKit, SwiftUI, AppKit, Combine, XCTest, Darwin, CoreGraphics, or Apple-only APIs.
2. Output EXACTLY these five sections in order (no extra markdown headings or commentary outside them):
===TASK===
(2-4 clear, self-contained sentences specifying the exact behavior, edge cases, and error/return rules.)
===CONTEXT===
```swift
(Pre-existing declarations: 1-3 protocols, enums, structs, error types, or typealiases that already exist in scope. MUST be non-empty.)
```
===ENTRYPOINT===
```swift
(The exact single top-level declaration header to implement, e.g. `struct RateLimiter: PolicyChecker` or `final class EventRouter<Event: Hashable>` or `extension Array where Element: Comparable`.)
```
===SOLUTION===
```swift
(Complete, clean, idiomatic Swift implementation matching ===ENTRYPOINT=== and using ===CONTEXT===. NEVER redeclare any protocol, enum, struct, class, actor, or typealias from ===CONTEXT===. NEVER include `assert(...)`, `print(...)`, or test code inside ===SOLUTION===.)
```
===TESTS===
```swift
(6-10 thorough top-level `assert(...)` statements verifying normal cases, boundary/empty cases, error throwing (`do { ... } catch`), and tricky edge cases. NEVER redeclare anything from ===CONTEXT=== or ===SOLUTION===. NEVER use XCTest or trivial `assert(true)`.)
```
3. Swift compilation precision:
   - Never index `String` with `Int`; use `Array(str)`, `String.Index`, or `str.unicodeScalars`.
   - Be explicit with `Double`/`Int` conversions, `Substring` -> `String(...)`, and `Optional` unwrapping.
   - If conforming a struct to a protocol with mutating methods, mark them `mutating`.
   - In ===TESTS===, wrap every throwing call in `do { ... } catch` or `try?` (NEVER bare top-level `try` that crashes on error!).
   - Keep code concise and idiomatic (no verbose boilerplate comments); make all test assertions deterministic."""

TRACK_B_SYSTEM_PROMPT = """You are a principal Swift 6.4 algorithms engineer creating self-contained, compiler-verified algorithmic Swift function challenges for Linux Foundation (`swiftc -swift-version 5 -Onone`).

STRICT REQUIREMENTS:
1. Linux Foundation ONLY: use only Swift standard library and `Foundation` (already imported by the harness). NEVER import UIKit, SwiftUI, AppKit, Combine, XCTest, or Darwin.
2. Output EXACTLY these five sections in order (no extra commentary outside them):
===TASK===
(2-4 precise sentences describing the exact function behavior, parameter constraints, return format, and edge-case rules like empty collections, negative numbers, ties, or invalid inputs.)
===CONTEXT===
NONE
===ENTRYPOINT===
```swift
(A single top-level Swift function signature with full parameter and return types, e.g. `func longestBalancedSlice(_ nums: [Int]) -> Int`.)
```
===SOLUTION===
```swift
(Complete, clean, efficient Swift function implementation matching ===ENTRYPOINT===. You may define private/nested helper functions if needed, but NEVER include `assert(...)`, `print(...)`, or test code inside ===SOLUTION===.)
```
===TESTS===
```swift
(8-12 rigorous top-level `assert(...)` statements testing normal cases, empty/single-element inputs, negative/zero values, duplicates, boundary values, and tricky corner cases. NEVER redeclare the function. NEVER use XCTest or trivial `assert(true)`.)
```
3. Swift compilation precision:
   - Never index `String` with `Int`; convert via `Array(s)` or use `String.Index`.
   - Watch Swift `Character` vs `String`, `ArraySlice` indexing (convert with `Array(...)`), explicit `Double(x)` / `Int(x)` casts, and `0..<n` range safety when `n == 0`!
   - Keep code concise (no verbose comments) and double-check every single test assertion by hand so 100% of assertions are mathematically exact."""


# --- Rich, non-overlapping Round 3 Curricula ---

TRACK_A_DOMAINS: list[tuple[str, list[str]]] = [
    (
        "Protocols & Associated Types",
        [
            "protocol DataTransformer with associatedtype Source and Target plus a ChainedTransformer combining two transformers",
            "protocol CacheEvictionPolicy with associatedtype Key: Hashable and a BoundedKVStore generic over any policy",
            "protocol QueryFilter with associatedtype Item and composite AndFilter/OrFilter/NotFilter types",
            "protocol StateTransition with associatedtype State: Equatable and Event plus a FiniteStateMachine runner with transition log",
            "protocol RateQuotaPolicy with associatedtype ClientID: Hashable and a SlidingWindowQuotaTracker using explicit timestamps",
            "protocol SchemaValidator with associatedtype Value and ErrorType accumulating all field failures",
            "protocol MetricAggregator with associatedtype Sample and Summary computing streaming min/max/mean/percentile",
            "protocol TaskDependency with associatedtype TaskID: Hashable and a DependencyPlanner returning topological execution waves",
            "protocol StreamParser with associatedtype Chunk and Output parsing chunked framed messages across boundaries",
            "protocol DiffEngine with associatedtype Element: Equatable computing minimal patch operations and applying them",
            "protocol RoutingRule with associatedtype Request and Response plus a PriorityRouter matching first eligible rule",
            "protocol RetryStrategy with associatedtype AttemptContext computing deterministic backoff delays with max retry cap",
        ],
    ),
    (
        "Generics & Collections",
        [
            "generic FixedRingBuffer<Element> conforming to Sequence with overwrite-oldest option and peekFront/peekBack",
            "generic IndexedPriorityQueue<Key: Hashable, Priority: Comparable> supporting insert, popMin, and updatePriority",
            "generic OrderedSet<Element: Hashable> preserving insertion order with O(1) contains, union, intersection, and subscript",
            "generic BiDirectionalMap<A: Hashable, B: Hashable> enforcing 1-to-1 bijection with safe overwrite semantics",
            "generic PrefixTrie<Value> mapping String keys to generic values with longestPrefixMatch and keysWithPrefix",
            "generic DisjointSetForest<Element: Hashable> with union, connected, componentSize, and componentCount",
            "generic SparseVector<Scalar: Numeric & Equatable> with dotProduct, addition, and nonZeroCount",
            "generic SlidingWindowStats<T: FloatingPoint> maintaining rolling mean and variance over capacity N",
            "generic LRUCache<Key: Hashable, Value> implemented cleanly with capacity limit, get, put, and eviction count",
            "generic MultiMap<Key: Hashable, Value: Equatable> storing ordered unique values per key with invert()",
            "generic IntervalTree / DisjointIntervalSet<Bound: Comparable & Strideable> supporting add, remove, and contains",
            "generic VersionedStore<Key: Hashable, Value> supporting set, get(atVersion:), commit(), and rollback()",
        ],
    ),
    (
        "Indirect Enums & Recursive ASTs",
        [
            "indirect enum ArithExpr (number, variable, neg, add, sub, mul, div) with evaluate(env:) throws and constantFold()",
            "indirect enum LogicFormula (lit, sym, not, and, or, implies) with evaluate, freeVariables, and toNNF()",
            "indirect enum FileNode (file(name, bytes), folder(name, children)) with totalSize, find(predicate:), and pathLookup",
            "indirect enum QueryAST (eq, gt, lt, contains, and, or, not) evaluating against [String: Any] or typed FieldValue rows",
            "indirect enum SExpr (atom, intVal, list) with parser from String, prettyPrinter, and depth calculation",
            "indirect enum TemplateNode (text, variable, ifBlock, repeatBlock) rendering against a context dictionary",
            "indirect enum PermissionExpr (grant, deny, allOf, anyOf) evaluating role sets with explanation trace",
            "indirect enum RouteTree (staticSeg, paramSeg, wildcard, leaf) matching URL paths and extracting params",
            "indirect enum BalancedBST<T: Comparable> with insert, contains, min, max, kthSmallest, and rangeQuery",
            "indirect enum DecisionNode (leaf, branch(feature, threshold, low, high)) classifying feature vectors and pruning",
        ],
    ),
    (
        "Error Handling & Optionals",
        [
            "typed ConfigLoader parsing key=value lines into typed Int/Bool/Double/String with line-numbered ConfigError",
            "TransactionLedger supporting deposit, withdraw, transfer, hold, and release with typed AccountError rollback",
            "Validated<Value, Err> enum (valid/invalid([Err])) with map, zip, and collectAll error accumulation",
            "CLIOptionsParser parsing short flags (-v), long options (--port=8080), and positional args with typed ParseError",
            "SemVer struct with failable init?(parsing:), Comparable ordering including prerelease tags, and bump(major/minor/patch)",
            "Fraction struct (numerator, denominator) normalizing GCD, rejecting zero denominator via throws, and Arithmetic ops",
            "CircuitBreaker struct (closed, open, halfOpen) using explicit timestamps with TypedBreakerError on open calls",
            "SafePathNormalizer normalizing '.', '..', and preventing directory escape above a sandbox root with PathError",
            "BookingCalendar preventing overlapping room reservations with ConflictError and suggesting next free slot",
            "CouponEngine validating expiry, minSpend, usageLimit, and stackability rules returning Result<Discount, CouponError>",
        ],
    ),
    (
        "String.Index, Unicode & Parsing",
        [
            "CSVParser supporting quoted commas, escaped double quotes, multiline fields, and header-mapped dictionaries",
            "INIParser parsing [section] headers, comments (#/;), key=value pairs, and typed lookup helpers",
            "MiniMarkdownTokenizer tokenizing headings, inline code, bold, italic, and links into an enum token stream",
            "QueryStringCodec encoding/decoding URL query parameters with percent-encoding and repeated keys",
            "SlugGenerator & CaseConverter converting between camelCase, PascalCase, snake_case, and kebab-case with acronyms",
            "GlobMatcher matching *, ?, and [abc] character classes on Swift Strings without NSRegularExpression",
            "TemplateFormatter interpolating {{key|default}} placeholders with strict/lenient missing-key modes",
            "TextWrapper wrapping Unicode strings to maxWidth with hyphenation/word preservation and alignment options",
            "BracketLinter validating nested (), [], {}, single/double quoted strings with escaped chars and line/col errors",
            "DiffFormatter producing unified line-diff hunks (equal, insert, delete) between two multiline strings",
        ],
    ),
    (
        "Foundation & Codable",
        [
            "Codable struct with custom init(from:) decoding flexible fields (Int or numeric String, Bool or 'yes'/'no') and default values",
            "Codable tagged enum (EventPayload) encoding/decoding `{type, data}` JSON with custom CodingKeys and unknown-type fallback",
            "BinaryBuffer reader/writer operating on Foundation Data for big-endian UInt16/UInt32/Int64 and length-prefixed UTF-8",
            "JSONPatchApplier applying add/remove/replace operations to a Codable JSONValue enum tree",
            "Base32Codec encoding/decoding Foundation Data to/from RFC 4648 Base32 strings with padding validation",
            "InMemoryRepository<Entity: Identifiable & Codable> supporting CRUD, predicate filter, and JSON snapshot export/import",
            "AuditLogSerializer encoding/decoding newline-delimited JSON (NDJSON) records with checksum validation",
            "CurrencyMoney Codable struct storing integer minor units (cents) with currency mismatch error checking",
            "DurationParser parsing '2h30m15s' / '450ms' into TimeInterval and formatting canonical human strings",
            "FlatJSONFlattener converting nested Codable JSON objects to dot-path dictionaries and unflattening them back",
        ],
    ),
    (
        "Property Wrappers & KeyPaths",
        [
            "@propertyWrapper BoundedValue<T: Comparable> constraining writes to a ClosedRange with projectedValue reporting clamp count",
            "@propertyWrapper TrimmedNonEmpty trimming whitespace and rejecting empty updates by keeping previous value + $wasRejected",
            "@propertyWrapper Audited<Value: Equatable> recording change history and previousValue via projectedValue",
            "@propertyWrapper Defaulted<T> providing a fallback value when nil is assigned and exposing $isUsingDefault",
            "@propertyWrapper NormalizedCase transforming String values via an injected CaseStyle enum",
            "@propertyWrapper RateLimitedValue<T> accepting updates only if timestamp delta >= cooldown via projectedValue",
            "KeyPathSorter<Element> composing multiple SortDescriptor<Element> rules using KeyPath<Element, Value> for multi-key sorting",
            "KeyPathValidator<Model> registering typed field rules via KeyPath<Model, Field> and returning field-keyed errors",
        ],
    ),
    (
        "Classes, Inheritance & Semantics",
        [
            "EventEmitter class supporting typed listener tokens, once-listeners, unsubscribe, and re-entrant safe dispatch",
            "UndoRedoStack<State> class with coalesce-key support, maxCapacity, undo(), redo(), and transaction grouping",
            "ObservableBox<Value: Equatable> class notifying weak/tokened observers only when value changes",
            "ObjectPool<Item: AnyObject> class managing checkout, checkin, maxSize, and factory creation with stats",
            "WeightedGraph class supporting addEdge, removeEdge, shortestPath (Dijkstra), and connectedComponents",
            "HierarchicalLogger class with parent-child level inheritance and pluggable Sink protocol",
            "MemoizedEvaluator<Input: Hashable, Output> class with hit/miss metrics, invalidation, and max cache entries",
            "DocumentCursor class tracking line/column position, selection range, insert, delete, and word-boundary navigation",
        ],
    ),
    (
        "Extensions on Standard Library Types",
        [
            "Sequence extension providing chunked(into:), windowed(size:step:), grouped(by:), and uniquePreservingOrder()",
            "Array extension providing binarySearchInsertionIndex(for:), safe subscript, rotated(by:), and partitionedStable(by:)",
            "Dictionary extension providing deepMerge, mapKeys, compactMapValuesKeepingConflicts, and invertedToArrays()",
            "String extension providing safe subscript(offset:), linesTrimmed(), commonPrefix/Suffix, and levenshteinDistance(to:)",
            "Collection extension where Element: Numeric providing prefixSums(), runningAverage(), and dotProduct(with:)",
            "Comparable extension providing bounded(within:), isBetween, and Range/ClosedRange overlap & gap helpers",
            "Set extension providing symmetricPartitions, powerSet(maxSize:), and jaccardSimilarity(with:)",
            "Result extension providing recover, mapBoth, zip3, and sequence([Result<T, E>]) -> Result<[T], E>",
        ],
    ),
    (
        "Closures & Functional Pipelines",
        [
            "MiddlewarePipeline<Context> executing async-free (Context, next) closures in order with short-circuit and post-hooks",
            "LazyStream<Element> wrapping pull-based closures with map, filter, take, drop, zip, and collect",
            "BatchFlusher<Item> buffering items and invoking an onFlush closure when maxItems or maxBytes threshold triggers",
            "ParserCombinator<Output> struct wrapping (Substring) -> (Output, Substring)? with map, flatMap, orElse, and many",
            "SchedulerQueue running prioritized closures with deterministic virtual clock advance(by:)",
            "RuleEngine<Fact, Action> compiling predicate closures with priority ordering and first/all match modes",
            "Memoize & DebounceSimulator functional helpers with explicit timestamp clock injection for deterministic testing",
            "DataPipeline<Input, Output> supporting branching, error recovery fallback closures, and step timing hooks",
        ],
    ),
    (
        "Concurrency & Thread Safety",
        [
            "thread-safe AtomicCounter and AtomicBox<T> using NSLock with get, set, swap, and atomic update closure verified under DispatchQueue.concurrentPerform",
            "thread-safe ConcurrentCache<Key: Hashable, Value> using DispatchQueue concurrent barrier with get, set, getOrInsert, and count",
            "thread-safe BoundedBlockingBuffer<Element> using NSLock supporting tryPush, tryPop, drainAll, and capacity stats",
            "thread-safe MetricRegistry using NSLock recording concurrent counter updates and histogram buckets",
            "thread-safe TokenBucketLimiter using NSLock and injected virtual clock supporting concurrent tryAcquire(tokens:at:)",
            "thread-safe WorkDeduplicator<Key: Hashable, Value> coalescing duplicate work keys cleanly under NSLock",
            "thread-safe RingLogBuffer<Entry> using NSLock capturing fixed-capacity concurrent log entries in order",
            "thread-safe ReadWriteStore<Key: Hashable, Value> using concurrent DispatchQueue with snapshot() and batchUpdate()",
        ],
    ),
    (
        "Domain Mini-Systems (Multi-Type Context)",
        [
            "InventoryWarehouse implementing StockManager protocol using pre-existing SKU, StockItem, and WarehouseError types",
            "FeatureFlagEvaluator implementing FlagService protocol with pre-existing FlagRule, UserContext, and RolloutBucket types",
            "InvoiceCalculator implementing BillingEngine protocol with pre-existing LineItem, TaxRule, DiscountCode, and InvoiceSummary types",
            "PacketRouter implementing NetworkSwitch protocol with pre-existing Packet, CIDRRule, and RouteAction types",
            "TaskBoard implementing KanbanService protocol with pre-existing Card, ColumnLimit, and BoardError types",
            "RecipeScaler implementing KitchenPlanner protocol with pre-existing Unit, Ingredient, and Recipe types",
            "AccessControlEngine implementing Authorizer protocol with pre-existing Principal, Resource, Policy, and Decision types",
            "JobQueueWorker implementing JobProcessor protocol with pre-existing Job, JobStatus, and RetryPolicy types",
            "ExpressionSpreadsheet implementing CellEvaluator protocol with pre-existing CellRef, CellContent, and SheetError types",
            "NotificationDispatcher implementing AlertRouter protocol with pre-existing Alert, Channel, QuietHours, and DeliveryResult types",
        ],
    ),
]

TRACK_B_DOMAINS: list[tuple[str, list[str]]] = [
    (
        "String & Unicode Algorithms",
        [
            "find the longest substring with at most K distinct characters (handling Unicode characters via Array(s))",
            "encode and decode strings with run-length compression supporting escaped digits and multi-digit counts",
            "compute minimum window substring of s containing all characters of t with multiplicities",
            "group anagrams preserving first-seen group order and sorted order within each group",
            "find all start indices (character offsets) of pattern anagrams inside a Swift String",
            "validate and normalize IPv4 and IPv6 address strings returning 'IPv4', 'IPv6', or 'Neither'",
            "decode nested repeat strings like '3[a2[c]]' with multi-digit counts and malformed-input fallback",
            "compute longest palindromic substring returning the lexicographically smallest on ties",
            "check if one string is an edit distance <= 1 from another (insert, delete, or replace one character)",
            "justify text lines to exact width L distributing extra spaces evenly left-to-right",
            "parse and evaluate a string containing +, -, *, / and nested parentheses with integer division toward zero",
            "find the smallest lexicographical subsequence containing all distinct characters of s exactly once",
            "implement wildcard matching supporting '?' and '*' using O(m*n) DP or linear backtracking",
            "convert a non-negative integer up to 999,999,999 into English words with exact spacing",
            "find longest repeating character replacement window with at most K character flips",
            "reverse only the vowels or only ASCII letters in a string while keeping other characters fixed",
            "compress consecutive duplicate words case-insensitively while preserving original first casing",
            "compute the Z-array or KMP prefix-function array for a Swift String",
            "find minimum number of deletions to make character frequencies strictly unique",
            "reorganize a string so no two adjacent characters are identical, returning empty string if impossible",
        ],
    ),
    (
        "Arrays, Two-Pointers & Sliding Window",
        [
            "find all unique triplets summing to target K in sorted order",
            "find maximum subarray sum with at most one element deletion allowed",
            "compute trapped rainwater volume given elevation bars [Int]",
            "find the length of the shortest contiguous subarray with sum >= target (handling negative numbers via prefix monotonic deque)",
            "find maximum product subarray handling zeros and negative numbers without overflow on normal inputs",
            "count subarrays whose sum equals K (handling negative values via prefix-sum dictionary)",
            "find the maximum sum of two non-overlapping subarrays of lengths L and M",
            "partition an array into the minimum number of contiguous chunks so sorting each chunk sorts the whole array",
            "find the K-th smallest element in a row-and-column-sorted matrix",
            "compute product of array except self without using division, handling zeros cleanly",
            "find minimum swaps required to group all 1s together in a circular binary array",
            "find longest mountain subarray (strictly increasing then strictly decreasing) length",
            "count pairs (i, j) with i < j and nums[i] + nums[j] within [low, high]",
            "find the maximum consecutive 1s after flipping at most K zeros",
            "rotate an array right by K steps handling K > count and empty arrays",
            "find first missing positive integer in O(n) time",
            "compute sliding window maximum array for window size K",
            "find minimum size subarray whose removal leaves remaining array strictly increasing",
            "find longest turbulent subarray where comparison signs alternate",
            "merge K sorted integer arrays into one sorted array without flattening everything first",
        ],
    ),
    (
        "Intervals, Sorting & Greedy",
        [
            "merge overlapping closed intervals [(Int, Int)] and return sorted disjoint intervals",
            "insert a new interval into sorted disjoint intervals and merge any overlaps",
            "compute minimum number of meeting rooms needed for half-open intervals [(Int, Int)]",
            "find minimum number of intervals to remove so the rest are non-overlapping",
            "compute the intersection list of two sorted disjoint interval lists",
            "assign tasks with cooldown N to compute minimum total CPU intervals",
            "compute minimum number of jumps to reach the last index, returning -1 if unreachable",
            "find minimum gas-station starting index to complete a circular route, or -1",
            "schedule weighted non-overlapping jobs to maximize total profit",
            "partition a string into maximum parts so each letter appears in at most one part",
            "distribute minimum candies to children with ratings so higher-rated neighbors get more",
            "reconstruct a queue of (height, inFrontCount) pairs into valid order",
            "find minimum number of arrows to burst all horizontal balloon intervals",
            "compute maximum profit from at most K stock buy/sell transactions",
            "find minimum platforms / max overlap timestamp across event intervals",
        ],
    ),
    (
        "Stacks, Queues & Monotonic Structures",
        [
            "compute largest rectangle area in a histogram [Int]",
            "compute daily temperatures waiting days until a warmer day using a monotonic stack",
            "compute next greater element in a circular array [Int]",
            "simplify a Unix file path resolving '.', '..', and repeated slashes",
            "compute sum of subarray minimums modulo 1_000_000_007 using monotonic stack",
            "remove K digits from a numeric string to produce the smallest possible non-negative integer string",
            "simulate asteroid collisions (positive moving right, negative moving left)",
            "compute score of balanced parentheses string where ()=1, AB=A+B, (A)=2*A",
            "find minimum additions of '(' or ')' to make a parentheses string valid",
            "evaluate Reverse Polish Notation tokens with +, -, *, / (truncating toward zero)",
            "convert infix arithmetic expression string to Reverse Polish Notation (Shunting-Yard)",
            "find longest valid parentheses substring length",
            "compute maximal rectangle of 1s in a 2D binary matrix using histogram reduction",
            "validate whether a popped sequence can come from a pushed sequence on a stack",
            "find the visibility count of taller buildings to the right for each position",
        ],
    ),
    (
        "Dynamic Programming & Memoization",
        [
            "compute minimum coins needed for amount (or -1) AND number of distinct combinations",
            "compute length of longest increasing subsequence in O(n log n)",
            "compute Levenshtein edit distance between two Swift Strings",
            "compute longest common subsequence string (not just length) of two Strings",
            "solve 0/1 knapsack returning maximum value for given weights, values, and capacity",
            "check whether an array of positive integers can be partitioned into two equal-sum subsets",
            "count distinct ways to decode a digit string where '1'..'26' map to 'A'..'Z'",
            "compute minimum path sum from top-left to bottom-right in a grid moving right or down",
            "solve word break checking if string s can be segmented into dictionary words",
            "compute longest palindromic subsequence length in a string",
            "solve house robber on a circular street of houses",
            "compute minimum cuts needed to partition a string into palindromes",
            "compute number of distinct subsequences of s that equal t",
            "solve burst balloons / matrix chain multiplication minimum scalar multiplications",
            "compute length of longest arithmetic progression subsequence in an integer array",
            "find maximum square of 1s area in a 2D binary matrix",
            "count unique paths in a grid with obstacle cells",
            "solve egg drop minimum moves for E eggs and F floors",
        ],
    ),
    (
        "Graphs, BFS, DFS & Shortest Paths",
        [
            "compute Kahn's topological ordering of N nodes with directed edges, returning empty array on cycle",
            "compute Dijkstra shortest distances from source on weighted directed adjacency list (returning -1 for unreachable)",
            "count islands and compute maximum island area in a 2D grid",
            "compute shortest path length in a binary grid from (0,0) to (r-1,c-1) with 8-directional moves",
            "check if an undirected graph is bipartite (2-colorable)",
            "compute minimum spanning tree total weight using Kruskal's algorithm with Union-Find",
            "find all bridges (critical connections) in an undirected graph using Tarjan's algorithm",
            "compute word ladder shortest transformation length between beginWord and endWord",
            "find shortest path with at most K obstacle eliminations in a 2D grid",
            "compute Bellman-Ford shortest distances detecting negative cycles",
            "find minimum height tree root nodes in an undirected tree",
            "count strongly connected components in a directed graph (Kosaraju or Tarjan)",
            "compute multi-source BFS distance to nearest 0 for every cell in a binary matrix",
            "check if all courses can be finished and return lexicographically smallest valid order",
            "compute cheapest flight price with at most K stops",
        ],
    ),
    (
        "Trees, Recursion & Backtracking",
        [
            "generate all valid combinations of N pairs of balanced parentheses in sorted order",
            "solve N-Queens returning total count of distinct valid board placements",
            "generate all unique permutations of an integer array that may contain duplicates",
            "find all unique combinations of candidates summing to target (each used once)",
            "validate a partially filled 9x9 Sudoku board represented as [[Character]]",
            "search whether a word exists in a 2D character grid via orthogonal adjacent cells without reuse",
            "partition a string into all possible lists of palindrome substrings",
            "generate all valid IPv4 addresses by inserting three dots into a digit string",
            "restore all distinct subsets (power set) of an array with duplicate elements",
            "serialize and deserialize a level-order binary tree array representation computing diameter and max path sum",
            "solve subset sum returning the lexicographically first subset achieving target or nil",
            "generate Gray code sequence of bit length N",
            "compute total number of unique structurally distinct BSTs for N nodes (Catalan DP)",
            "find lowest common ancestor in a parent-array tree representation",
        ],
    ),
    (
        "Math, Number Theory & Bitwise",
        [
            "compute Sieve of Eratosthenes primes up to N and prime factorization with exponents [(Int, Int)]",
            "compute modular exponentiation (base^exp mod m) safely using repeated squaring",
            "solve extended Euclidean algorithm returning (gcd, x, y) such that ax + by = gcd",
            "convert between arbitrary bases 2..36 handling zero and negative numbers",
            "compute integer square root floor(sqrt(n)) via binary search without floating-point precision errors",
            "find the single non-duplicate element when every other element appears three times",
            "find the two unique elements when every other element appears twice using XOR partitioning",
            "compute trailing zeros in N! and count total digit '1' occurrences from 1 to N",
            "compute Pascal's triangle row K and binomial coefficient C(n, k) avoiding overflow via GCD reduction",
            "check if a number is a happy number using Floyd's cycle detection",
            "divide two integers without *, /, or % clamping to Int32 bounds",
            "compute bitwise AND of all integers in inclusive range [left, right]",
            "count set bits for every integer 0...n in O(n) time",
            "find next lexicographically greater permutation of digits in an integer (or -1)",
            "compute fraction to recurring decimal string like '0.(3)' or '-0.1(6)'",
        ],
    ),
    (
        "Matrix, Geometry & Simulation",
        [
            "traverse an m x n matrix in clockwise spiral order",
            "rotate an n x n matrix 90 degrees clockwise in-place / returning rotated copy",
            "compute diagonal zig-zag traversal of an m x n matrix",
            "simulate one generation of Conway's Game of Life on a bounded 2D grid",
            "compute convex hull (Andrew's monotone chain) of 2D integer points sorted counter-clockwise",
            "find maximum number of collinear 2D integer points using normalized slope GCD pairs",
            "compute total area covered by the union of axis-aligned rectangles",
            "determine if two line segments (p1, q1) and (p2, q2) intersect including collinear overlaps",
            "simulate robot movement commands (L, R, G) and detect if path is bounded in a circle",
            "compute 2D prefix sum range query evaluator over a list of rectangle queries",
            "transpose and multiply two matrices returning nil on dimension mismatch",
            "compute flood fill on a 2D image grid from (sr, sc) to newColor handling same-color no-op",
        ],
    ),
    (
        "Swift Type-Safety & Collection Pitfalls",
        [
            "compute weighted average and median of [Double] returning nil on empty input and handling NaN/negative weights",
            "parse messy numeric strings into sorted unique [Int] ignoring invalid tokens and clamping out-of-range values",
            "compute character frequency histogram [(Character, Int)] sorted by descending count then Unicode scalar",
            "merge two sorted arrays of tuples [(String, Int)] summing values for matching keys",
            "find all indices where a sliding sub-array matches a target pattern using ArraySlice safely",
            "transpose a jagged [[Int]] array padding missing columns with an Optional nil -> [[Int?]]",
            "compute running dictionary of top-K most frequent words from a text paragraph (case-insensitive, punctuation-stripped)",
            "flatten arbitrarily nested string-encoded integer lists like '[1,[2,[3,4]],5]' into [Int]",
            "validate balanced HTML-like tags (<tag>...</tag> and self-closing <br/>) returning Bool",
            "compute exact calendar date arithmetic (isLeapYear, daysBetween two (y,m,d) tuples) without timezone bugs",
            "rank competition participants by multi-criteria tuple (score desc, penalty asc, name asc) with dense ranking ties",
            "convert Roman numerals to Int and Int (1...3999) to Roman numerals rejecting invalid subtractive sequences",
        ],
    ),
]


@dataclass(frozen=True)
class SeedSpec:
    seed_id: str
    track: str  # "context_unit" | "algo_unit"
    category: str
    topic: str
    difficulty: str
    variant: int


def build_curriculum(n_context: int, n_algo: int, seed: int = 42) -> list[SeedSpec]:
    """Deterministically build a balanced, non-repeating list of Round 3 task seeds."""
    rng = random.Random(seed)
    diffs = ["easy", "medium", "medium", "hard"]

    ctx_pool: list[tuple[str, str]] = []
    for cat, topics in TRACK_A_DOMAINS:
        for t in topics:
            ctx_pool.append((cat, t))

    algo_pool: list[tuple[str, str]] = []
    for cat, topics in TRACK_B_DOMAINS:
        for t in topics:
            algo_pool.append((cat, t))

    ctx_specs: list[SeedSpec] = []
    variant = 0
    while len(ctx_specs) < n_context:
        order = list(ctx_pool)
        rng.shuffle(order)
        variant += 1
        for cat, topic in order:
            if len(ctx_specs) >= n_context:
                break
            idx = len(ctx_specs)
            diff = diffs[(idx + variant) % len(diffs)]
            ctx_specs.append(
                SeedSpec(
                    seed_id=f"r3_ctx_{idx:04d}",
                    track="context_unit",
                    category=cat,
                    topic=topic,
                    difficulty=diff,
                    variant=variant,
                )
            )

    algo_specs: list[SeedSpec] = []
    variant = 0
    while len(algo_specs) < n_algo:
        order = list(algo_pool)
        rng.shuffle(order)
        variant += 1
        for cat, topic in order:
            if len(algo_specs) >= n_algo:
                break
            idx = len(algo_specs)
            diff = diffs[(idx + variant) % len(diffs)]
            algo_specs.append(
                SeedSpec(
                    seed_id=f"r3_algo_{idx:04d}",
                    track="algo_unit",
                    category=cat,
                    topic=topic,
                    difficulty=diff,
                    variant=variant,
                )
            )

    # Interleave Track A and Track B so partial/budget-capped runs stay balanced!
    specs: list[SeedSpec] = []
    i = j = 0
    while i < len(ctx_specs) or j < len(algo_specs):
        if i < len(ctx_specs):
            specs.append(ctx_specs[i])
            i += 1
        if j < len(algo_specs):
            specs.append(algo_specs[j])
            j += 1
    return specs


def build_user_prompt(spec: SeedSpec) -> str:
    if spec.track == "context_unit":
        variant_angles = [
            "Focus on protocol adoption with a custom Error enum in ===CONTEXT=== and an implementing struct or class in ===SOLUTION===.",
            "Focus on generic types with `where` constraints or `associatedtype` in ===CONTEXT=== and a concrete generic implementation in ===SOLUTION===.",
            "Focus on supporting domain structs/enums/typealiases in ===CONTEXT=== and a stateful engine/manager/extension in ===SOLUTION===.",
            "Focus on edge-case error handling, value semantics, and clean Swift standard-library idioms using pre-existing declarations in ===CONTEXT===.",
            "Focus on a fresh concrete scenario with distinct type names, helper methods, and non-trivial multi-step test assertions.",
        ]
        angle = variant_angles[(spec.variant - 1) % len(variant_angles)]
        return (
            f"Create a {spec.difficulty}-difficulty Swift task in category '{spec.category}'.\n"
            f"Core concept: {spec.topic}.\n"
            f"Design twist (variant #{spec.variant}): {angle}\n"
            "Ensure concrete, distinctive names and make sure ===SOLUTION=== NEVER redeclares anything from ===CONTEXT===."
        )
    else:
        variant_twists = [
            "Write a clean, classic algorithmic problem with a concise Swift function signature and thorough edge-case tests.",
            "Give the problem a distinct real-world framing and concrete Swift function name, testing boundary and empty inputs heavily.",
            "Add a slightly harder twist (e.g., tie-breaking rule, return-nil on invalid input, or extra constraint) with exact tests.",
            "Emphasize Swift type precision (e.g., Character/String.Index, tuples, Optionals, or negative/zero boundaries) in the spec and tests.",
            "Design a fresh concrete variation with unique function name and at least 10 edge-case assertions.",
        ]
        twist = variant_twists[(spec.variant - 1) % len(variant_twists)]
        return (
            f"Create a {spec.difficulty}-difficulty algorithmic Swift function task in category '{spec.category}'.\n"
            f"Core algorithm/skill: {spec.topic}.\n"
            f"Variation #{spec.variant}: {twist}\n"
            "Remember: ===CONTEXT=== must be `NONE`, and verify every single assert() expected value carefully."
        )


def parse_five_sections(text: str, *, require_context: bool) -> tuple[str, str, str, str, str] | None:
    """Parse ===TASK===, ===CONTEXT===, ===ENTRYPOINT===, ===SOLUTION===, ===TESTS===."""
    mt = SEC_TASK_RE.search(text)
    mc = SEC_CTX_RE.search(text)
    me = SEC_ENTRY_RE.search(text)
    ms = SEC_SOL_RE.search(text)
    mu = SEC_TESTS_RE.search(text)
    if not (mt and mc and me and ms and mu):
        return None

    task = mt.group(1).strip()
    raw_ctx = mc.group(1).strip()
    context = "" if raw_ctx.upper() in ("", "NONE", "N/A", "```SWIFT\nNONE\n```") else extract_code(raw_ctx).strip()
    if context.upper() in ("NONE", "N/A"):
        context = ""
    entrypoint = extract_code(me.group(1).strip()).strip()
    solution = extract_code(ms.group(1).strip()).strip()
    tests = extract_code(mu.group(1).strip()).strip()

    if len(task) < 25 or len(entrypoint) < 6 or len(solution.splitlines()) < 3:
        return None
    if require_context and len(context.splitlines()) < 2:
        return None
    if not require_context and context:
        # Track B should be standalone functions without pre-existing context
        context = ""

    combined = f"{context}\n{solution}\n{tests}"
    if any(bad in combined for bad in BANNED_FRAMEWORKS):
        return None

    # Never allow solution to redeclare context types
    if context and has_redeclaration(context, solution):
        return None

    # Solution must not leak test assertions or main print harnesses
    if "assert(" in solution or "precondition(" in tests and tests.count("assert(") < 4:
        return None
    min_asserts = 4 if require_context else 5
    if tests.count("assert(") < min_asserts:
        return None
    if TRIVIAL_ASSERT_RE.search(tests):
        return None

    return task, context, entrypoint, solution, tests


def format_algo_prompt(task: str, entrypoint: str) -> str:
    return (
        f"Write a Swift function for the following task.\n\n"
        f"Task: {task.strip()}\n\n"
        f"Implement this function:\n"
        f"```swift\n{entrypoint.strip()}\n```\n\n"
        "Return only the complete Swift implementation in a single ```swift code block. "
        "Do not include tests, example usage, or a main function."
    )


def _extract_error_lines(stderr: str, max_chars: int = 1800) -> str:
    """Prioritize actual `error:` lines over `warning:` noise when feeding compiler diagnostics to repair."""
    lines = stderr.splitlines()
    err_lines = [ln for ln in lines if "error:" in ln.lower() or "fatal error" in ln.lower() or "assertion failed" in ln.lower()]
    if err_lines:
        # Include up to 2 context lines around each error by falling back to tail if small
        snippet = "\n".join(err_lines)
        if len(snippet) < max_chars // 2:
            return (snippet + "\n---\n" + stderr[-(max_chars - len(snippet) - 6) :]).strip()
        return snippet[:max_chars]
    return stderr[-max_chars:]


LINE_REF_RE = re.compile(r"main\.swift:(\d+):")


def _annotate_failure_lines(source: str, diag: str, max_chars: int = 1900) -> str:
    """Attach exact failing source lines whenever `main.swift:<line>:` appears in diagnostics."""
    base = _extract_error_lines(diag, max_chars=max_chars // 2)
    src_lines = source.splitlines()
    line_nums = sorted({int(m.group(1)) for m in LINE_REF_RE.finditer(diag)})[:3]
    if not line_nums:
        return base
    snippets = []
    for ln in line_nums:
        lo = max(1, ln - 3)
        hi = min(len(src_lines), ln + 2)
        block = []
        for idx in range(lo, hi + 1):
            marker = ">>>" if idx == ln else "   "
            block.append(f"{marker} {idx:3d} | {src_lines[idx - 1]}")
        snippets.append("\n".join(block))
    return (base + "\n\nExact source around failing line(s):\n" + "\n...\n".join(snippets))[:max_chars]


def verify_in_docker(
    pool: CompilePool,
    context: str,
    solution: str,
    tests: str,
) -> tuple[bool, str, str]:
    """Compile & execute inside disposable Docker swift:6.4 sandbox.

    Also verifies that `context + solution` compiles standalone (solution does not depend on
    helper declarations accidentally placed inside `tests`).
    Returns (ok, status, diagnostic_stderr).
    """
    # Step 1: Compile context + solution standalone (ensures clean separation!)
    standalone_src = f"import Foundation\n\n{context}\n\n{solution}\n" if context else f"import Foundation\n\n{solution}\n"
    c0 = pool.compile(standalone_src, flags=FLAGS_SWIFT5)
    try:
        if not c0.ok:
            return False, "sol_compile_error", _annotate_failure_lines(standalone_src, c0.stderr)
    finally:
        cleanup_job(c0.job_dir)

    # Step 2: Compile & run context + solution + tests + pass marker
    full_src = assemble_unit_test_swift(solution, tests, context=context)
    c1 = pool.compile(full_src, flags=FLAGS_SWIFT5)
    try:
        if not c1.ok:
            return False, "test_compile_error", _annotate_failure_lines(full_src, c1.stderr)
        res = run_binary(c1.job_dir, image=pool.image, run_timeout_s=5)
        if res.status == "ok" and UNIT_PASS_MARKER in res.stdout:
            return True, "pass", ""
        raw_diag = res.stderr or res.stdout or f"exit_code={res.exit_code}"
        return False, f"run_{res.status}", _annotate_failure_lines(full_src, raw_diag)
    finally:
        cleanup_job(c1.job_dir)


def process_one_seed(
    spec: SeedSpec,
    client: DeepSeekClient,
    pool: CompilePool,
    dedup: HeldOutDedup,
    *,
    model_ctx: str,
    model_algo: str,
    max_repairs: int = 1,
) -> dict:
    """Generate, dedup, Docker-verify, and optionally self-repair a single Round 3 seed."""
    is_ctx = spec.track == "context_unit"
    model = model_ctx if is_ctx else model_algo
    sys_prompt = TRACK_A_SYSTEM_PROMPT if is_ctx else TRACK_B_SYSTEM_PROMPT
    user_msg = build_user_prompt(spec)

    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_msg},
    ]

    total_cost = 0.0
    total_in_hit = 0
    total_in_miss = 0
    total_out = 0
    repaired = False

    reply, u = client.chat(model=model, messages=messages, temperature=0.7, max_tokens=2000)
    total_cost += u["cost_usd"]
    total_in_hit += u["cache_hit_tokens"]
    total_in_miss += u["cache_miss_tokens"]
    total_out += u["completion_tokens"]

    parsed = parse_five_sections(reply, require_context=is_ctx)
    if not parsed:
        return {
            "seed_id": spec.seed_id,
            "track": spec.track,
            "category": spec.category,
            "model": model,
            "status": "parse_fail",
            "repaired": False,
            "cost_usd": round(total_cost, 6),
        }

    task, ctx, entry, sol, tests = parsed
    sft_user = format_context_prompt(task, ctx, entry) if is_ctx else format_algo_prompt(task, entry)

    contam, reason = dedup.check(sft_user, f"{ctx}\n{sol}\n{tests}")
    if contam:
        return {
            "seed_id": spec.seed_id,
            "track": spec.track,
            "category": spec.category,
            "model": model,
            "status": "dedup_dropped",
            "reason": reason,
            "repaired": False,
            "cost_usd": round(total_cost, 6),
        }

    ok, status, diag = verify_in_docker(pool, ctx, sol, tests)

    # 1-round (or 2-round for cheap algo flash) compiler/assertion self-repair with exact failing line!
    effective_repairs = max_repairs if is_ctx else max(max_repairs, 2)
    attempt = 0
    while not ok and attempt < effective_repairs:
        attempt += 1
        repair_user = (
            f"The Swift 6.4 Linux verifier failed with status `{status}`:\n"
            f"```\n{diag[:1800]}\n```\n\n"
            "Inspect the exact failing line above carefully (check whether the bug is in ===SOLUTION=== or the expected value in ===TESTS===). "
            "Fix the bug cleanly and return ALL FIVE sections (`===TASK===`, `===CONTEXT===`, "
            "`===ENTRYPOINT===`, `===SOLUTION===`, `===TESTS===`) completely. "
            "Keep ===SOLUTION=== free of redeclarations and assertions, wrap any throwing test calls in `do/catch` or `try?`, and ensure every assert() passes."
        )
        repair_msgs = messages + [
            {"role": "assistant", "content": reply},
            {"role": "user", "content": repair_user},
        ]
        reply2, u2 = client.chat(model=model, messages=repair_msgs, temperature=0.3, max_tokens=2000)
        total_cost += u2["cost_usd"]
        total_in_hit += u2["cache_hit_tokens"]
        total_in_miss += u2["cache_miss_tokens"]
        total_out += u2["completion_tokens"]

        parsed2 = parse_five_sections(reply2, require_context=is_ctx)
        if not parsed2:
            status = "repair_parse_fail"
            break
        task, ctx, entry, sol, tests = parsed2
        sft_user = format_context_prompt(task, ctx, entry) if is_ctx else format_algo_prompt(task, entry)
        contam, reason = dedup.check(sft_user, f"{ctx}\n{sol}\n{tests}")
        if contam:
            status = "repair_dedup_dropped"
            break
        ok, status, diag = verify_in_docker(pool, ctx, sol, tests)
        if ok:
            repaired = True

    if not ok:
        return {
            "seed_id": spec.seed_id,
            "track": spec.track,
            "category": spec.category,
            "model": model,
            "status": status,
            "diag": diag[:300],
            "repaired": False,
            "cost_usd": round(total_cost, 6),
        }

    source_tag = "r3_deepseek_context_unit" if is_ctx else "r3_deepseek_algo_unit"
    sft_record = {
        "id": spec.seed_id,
        "source": source_tag,
        "category": spec.category,
        "difficulty": spec.difficulty,
        "teacher": model,
        "system": SYSTEM_PROMPT,
        "user": sft_user,
        "assistant": f"```swift\n{sol}\n```",
        "verified": "compile_and_test",
    }
    rl_record = {
        "id": spec.seed_id,
        "source": source_tag,
        "track": spec.track,
        "category": spec.category,
        "kind": "unit_assert",
        "system": SYSTEM_PROMPT,
        "user": sft_user,
        "context": ctx,
        "tests": tests,
        "pass_marker": UNIT_PASS_MARKER,
    }
    return {
        "seed_id": spec.seed_id,
        "track": spec.track,
        "category": spec.category,
        "model": model,
        "status": "pass",
        "repaired": repaired,
        "cost_usd": round(total_cost, 6),
        "cache_hit_tokens": total_in_hit,
        "cache_miss_tokens": total_in_miss,
        "completion_tokens": total_out,
        "prompt_hash": hashlib.sha256(sft_user.encode("utf-8")).hexdigest()[:16],
        "sft": sft_record,
        "rl": rl_record,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Round 3 DeepSeek targeted Swift generator (off-peak + Docker verified).")
    ap.add_argument("--out-dir", type=Path, default=REPO_DIR / "data/synth/round3")
    ap.add_argument("--model-ctx", default="deepseek-v4-pro", help="Model for Track A context/protocol tasks.")
    ap.add_argument("--model-algo", default="deepseek-v4-pro", help="Model for Track B algorithmic tasks.")
    ap.add_argument("--n-context", type=int, default=600, help="Target Track A context/protocol seeds.")
    ap.add_argument("--n-algo", type=int, default=600, help="Target Track B algorithmic seeds.")
    ap.add_argument("--max-budget-usd", type=float, default=4.50, help="Hard USD spend cap.")
    ap.add_argument("--max-repairs", type=int, default=1, help="Compiler/test self-repair rounds per task.")
    ap.add_argument("--api-workers", type=int, default=6, help="Concurrent DeepSeek API workers.")
    ap.add_argument("--swift-workers", type=int, default=4, help="Parallel Docker swift:6.4 compile workers.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--margin-minutes", type=int, default=5, help="Safety buffer before peak UTC windows.")
    args = ap.parse_args()

    ok_time, time_reason = is_off_peak_utc(margin_minutes=args.margin_minutes)
    print(f"Off-peak gate: {ok_time} — {time_reason}", flush=True)
    if not ok_time:
        raise SystemExit(f"ABORT: Refusing to run during/near peak hours ({time_reason}).")

    print("Docker Swift toolchain:", swift_version(backend="docker"), flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    state_path = args.out_dir / "r3_raw_state.jsonl"
    sft_path = args.out_dir / "r3_deepseek_sft.jsonl"
    rl_path = args.out_dir / "r3_deepseek_rl.jsonl"
    report_path = args.out_dir / "r3_report.json"

    # Resume cleanly from prior state
    done_ids: set[str] = set()
    prior_usd = 0.0
    prior_hashes: set[str] = set()
    if state_path.exists():
        with open(state_path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                done_ids.add(rec["seed_id"])
                prior_usd += float(rec.get("cost_usd", 0.0))
                if rec.get("prompt_hash"):
                    prior_hashes.add(rec["prompt_hash"])
        print(f"Resuming: {len(done_ids)} seeds already attempted (prior spend=${prior_usd:.4f})", flush=True)

    all_specs = build_curriculum(args.n_context, args.n_algo, seed=args.seed)
    pending = [s for s in all_specs if s.seed_id not in done_ids]
    print(
        f"Curriculum: {len(all_specs)} total ({args.n_context} context + {args.n_algo} algo), "
        f"{len(pending)} pending | models: ctx={args.model_ctx}, algo={args.model_algo} | cap=${args.max_budget_usd:.2f}",
        flush=True,
    )

    client = DeepSeekClient(
        max_budget_usd=args.max_budget_usd,
        off_peak_only=True,
        margin_minutes=args.margin_minutes,
        initial_usd_spent=prior_usd,
    )
    bal_before = client.get_balance()
    print("DeepSeek balance before run:", json.dumps(bal_before), flush=True)

    dedup = HeldOutDedup()
    write_lock = threading.Lock()
    stop_event = threading.Event()
    stop_reason = "completed"

    t0 = time.time()
    session_counts = Counter()

    def _run_seed(spec: SeedSpec) -> dict | None:
        if stop_event.is_set():
            return None
        try:
            return process_one_seed(
                spec,
                client,
                pool,
                dedup,
                model_ctx=args.model_ctx,
                model_algo=args.model_algo,
                max_repairs=args.max_repairs,
            )
        except (BudgetExceededError, OffPeakViolationError) as e:
            nonlocal stop_reason
            stop_reason = f"{type(e).__name__}: {e}"
            stop_event.set()
            return None
        except Exception as e:
            return {
                "seed_id": spec.seed_id,
                "track": spec.track,
                "category": spec.category,
                "status": "exception",
                "diag": str(e)[:300],
                "repaired": False,
                "cost_usd": 0.0,
            }

    with CompilePool(workers=args.swift_workers) as pool:
        with open(state_path, "a", encoding="utf-8") as sf_state, \
             open(sft_path, "a", encoding="utf-8") as sf_sft, \
             open(rl_path, "a", encoding="utf-8") as sf_rl:
            with ThreadPoolExecutor(max_workers=args.api_workers) as ex:
                # Submit in small waves so budget/off-peak stop takes effect promptly!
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
                                ph = res.get("prompt_hash", "")
                                if ph and ph in prior_hashes:
                                    res["status"] = "duplicate_prompt"
                                    session_counts["duplicate_prompt"] += 1
                                    session_counts["pass"] -= 1
                                else:
                                    if ph:
                                        prior_hashes.add(ph)
                                    sf_sft.write(json.dumps(res["sft"], ensure_ascii=False) + "\n")
                                    sf_rl.write(json.dumps(res["rl"], ensure_ascii=False) + "\n")
                                    sf_sft.flush()
                                    sf_rl.flush()
                                    if res.get("repaired"):
                                        session_counts["repaired_pass"] += 1
                            # Save compact state record without duplicating full payloads
                            compact = {k: v for k, v in res.items() if k not in ("sft", "rl")}
                            sf_state.write(json.dumps(compact, ensure_ascii=False) + "\n")
                            sf_state.flush()

                    elapsed_m = (time.time() - t0) / 60.0
                    done_now = sum(v for k, v in session_counts.items() if k != "repaired_pass")
                    passed_now = session_counts["pass"]
                    print(
                        f"[{elapsed_m:5.1f}m] done={done_now}/{len(pending)} | "
                        f"pass={passed_now} (repaired={session_counts['repaired_pass']}) | "
                        f"est_usd=${client.usage.usd_spent:.4f}/${args.max_budget_usd:.2f} | "
                        f"calls={client.usage.calls}",
                        flush=True,
                    )

    # Final full audit summary from disk
    all_sft = [json.loads(l) for l in open(sft_path, encoding="utf-8") if l.strip()] if sft_path.exists() else []
    all_rl = [json.loads(l) for l in open(rl_path, encoding="utf-8") if l.strip()] if rl_path.exists() else []
    all_state = [json.loads(l) for l in open(state_path, encoding="utf-8") if l.strip()] if state_path.exists() else []
    bal_after = client.get_balance()

    report = {
        "stop_reason": stop_reason,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "models": {"context": args.model_ctx, "algo": args.model_algo},
        "total_attempted": len(all_state),
        "total_sft_verified": len(all_sft),
        "total_rl_verified": len(all_rl),
        "by_source": dict(Counter(r["source"] for r in all_sft)),
        "by_category": dict(Counter(r["category"] for r in all_sft)),
        "state_statuses": dict(Counter(r["status"] for r in all_state)),
        "repaired_passes": sum(1 for r in all_state if r["status"] == "pass" and r.get("repaired")),
        "session_usage": client.usage.to_dict(),
        "balance_before": bal_before,
        "balance_after": bal_after,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n================ ROUND 3 DEEPSEEK REPORT ================", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
