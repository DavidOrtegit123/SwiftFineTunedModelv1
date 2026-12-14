"""Round 4 §2 Training Supply Audit (85 pending families, 108 members, 31 repair links).

Strictly $0 offline:
- Pins Checkpoint 9 control and Astra's Batch 9 decision overlay (`75/51`, exact 85-family
  `d3bf05bd...` and 108-member `2cca72a6...` digests).
- Records manual dispositions for all 85 families, all 108 members (including failed blind
  status on retained training-only rows), and all 31 repair links (confirming 24/31 are
  byte-identical no-op `broken_solution == repaired_solution` pairs and 7/31 belong to
  excluded families -> 0/31 usable repairs).
- Preserves all 3 earlier Batch 2/3 retains (`000701`, `000709`, `000751`), all prior blocks,
  and unchanged 75/51 holdout eligibility (`7f4925c5...` / `1e365936...`).
- Blocks entire affected families across SFT, RL, and repairs (`filter_blocked_records`).
- Writes checksummed evidence under `data/synth/round4/checkpoint9_training_audit/` and
  provides fail-closed `validate_training_audit()`.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any

from data_gen.dedup import file_sha256
from data_gen.round4_batch5 import fingerprint, read
from data_gen.round4_batch6 import BASE
from data_gen.round4_checkpoint6_review import filter_blocked_records
from data_gen.round4_checkpoint9_control import (
    PENDING_85_FAMILIES_SHA256,
    PENDING_108_MEMBERS_SHA256,
    PRIOR_BATCH23_RETAIN_IDS,
    SURVIVING_51_CTX_FAMILIES_SHA256,
    validate_checkpoint9_decision_overlay,
)
from data_gen.round4_batch9_control import SURVIVING_75_ALGO_FAMILIES_SHA256
from data_gen.round4_context_audit import _id_list_sha256
from data_gen.round4_lineage import _audit_overlaps, _read_jsonl
from data_gen.round4_quality import check_pairs, review_families
from data_gen.round4_quality_gate import check_sft_record

AUDIT_DIR = BASE / "checkpoint9_training_audit"

# Authoritative manual audit dispositions for all 85 pending training-only families.
# Format: family_id -> (family_decision, defect_class, reason, blocked_clean_siblings)
# family_decision in {"retain_training_only", "quarantine", "exclude"}
FAMILY_DISPOSITIONS: dict[str, tuple[str, str, str, list[str]]] = {
    # ===================== ALGORITHM (19 families, 26 members, 13 repairs) =====================
    "fam_b417ed3c1127ff7c": (
        "retain_training_only",
        "none",
        "Clean unbounded-knapsack DP for minPerfectSquares (`r4_b3_0019`, 0 repairs); guards n <= 0 (including Int.min) and Int.max + 1; 2x Docker original + boundary probe passed. Failed blind status (`indep_run_nonzero`) recorded.",
        [],
    ),
    # 6 algo families quarantined for invalid no-op repair links (broken_solution == repaired_solution);
    # their SFT/RL members all passed 2x Docker original + boundary probes (note r4_b3_0122 also has an unequal-bracket test input).
    "fam_312b11707a277226": (
        "quarantine",
        "noop_repair_link",
        "Both SFT/RL siblings (`r4_b3_0038`, `r4_b3_0092`) passed 2x Docker original + boundary probes cleanly, but linked repair `r4_b3_0092_repair1` is an invalid no-op (`broken_solution == repaired_solution`, test-only pilot fix). Quarantined whole-family pending repair-pair disposition policy.",
        ["r4_b3_0038", "r4_b3_0092"],
    ),
    "fam_312f68fd4c0fc952": (
        "quarantine",
        "noop_repair_link",
        "SFT/RL member `r4_b3_0039` passed 2x Docker original + Int.max/Int.min boundary probes cleanly, but linked repair `r4_b3_0039_repair1` is an invalid no-op (`broken_solution == repaired_solution`). Quarantined whole-family pending repair-pair disposition policy.",
        ["r4_b3_0039"],
    ),
    "fam_61196bd31e5f984f": (
        "quarantine",
        "noop_repair_link",
        "SFT/RL member `r4_b3_0171` passed 2x Docker original + Int.min/Int.max boundary probes cleanly, but linked repair `r4_b3_0171_repair1` is an invalid no-op (`broken_solution == repaired_solution`). Quarantined whole-family pending repair-pair disposition policy.",
        ["r4_b3_0171"],
    ),
    "fam_bcba95c51ccf9076": (
        "quarantine",
        "noop_repair_link",
        "Both SFT/RL siblings (`r4_b3_0037`, `r4_b3_0104`) passed 2x Docker original + Int.min/Int.max boundary probes cleanly, but both linked repairs (`r4_b3_0037_repair1`, `r4_b3_0104_repair1`) are invalid no-ops (`broken_solution == repaired_solution`). Quarantined whole-family pending repair-pair disposition policy.",
        ["r4_b3_0037", "r4_b3_0104"],
    ),
    "fam_bd524715d2694e93": (
        "quarantine",
        "noop_repair_link",
        "SFT/RL member `r4_b3_0044` passed 2x Docker original + Int.min/Int.max boundary probes cleanly, but linked repair `r4_b3_0044_repair1` is an invalid no-op (`broken_solution == repaired_solution`). Quarantined whole-family pending repair-pair disposition policy.",
        ["r4_b3_0044"],
    ),
    "fam_f3597f47c05130fe": (
        "quarantine",
        "noop_repair_link_and_test_precondition",
        "SFT/RL member `r4_b3_0122` passed 2x Docker original + boundary probes, but linked repair `r4_b3_0122_repair1` is an invalid no-op (`broken_solution == repaired_solution`) and test includes unequal bracket counts (`]][]][[[[`, 4 `]` vs 5 `[`).",
        [],
    ),
    # 12 algo families excluded for confirmed defects (10 dynamically confirmed via 2x Docker traps + 2 static/contract)
    "fam_0b4c9376614c63e5": (
        "exclude",
        "wrapping_arithmetic_without_policy",
        "`r4_q2_000157`: off-by-one bit-width guard (`zeros + ones >= Int.bitWidth`) masked by undocumented wrapping `&+` into `Int.min` and signed arithmetic right-shift without wrapping policy.",
        [],
    ),
    "fam_2b0fac10cef512a1": (
        "exclude",
        "numeric_overflow",
        "Both siblings (`r4_b3_0006`, `r4_b3_0166`) trap 2x in Docker (exit 133) with signed `Int` overflow on `abs(Int.min - 0)`; linked repair `r4_b3_0006_repair1` is also an invalid no-op.",
        [],
    ),
    "fam_309a45d22bea91eb": (
        "exclude",
        "contract_violation",
        "`r4_b3_0027`: violates explicit anti-overflow contract by computing unnormalized `2 * pos` instead of `pos - first`, and mixes heap-indexed traversal with compact-BFS test `[1, nil, 2, nil, 3, nil, 4]` silently dropping orphan node `3`; linked repair is also a no-op.",
        [],
    ),
    "fam_3748d7e2acf920be": (
        "exclude",
        "contract_contradiction",
        "`r4_q2_000406`: confirmed 2x in Docker (exit 133) — returns `-1` for empty array `[]`, contradicting explicit task prose requiring `0`.",
        [],
    ),
    "fam_488d8b5d09e798f2": (
        "exclude",
        "numeric_overflow_and_logic_bug",
        "Confirmed 2x in Docker (exit 133): `r4_q2_000304` overflows `Int` on `exactBinomialCoefficient(Int.max, 2)` and `r4_q2_000355` wrongly returns/tests `C(5, 7) == 1` and prematurely overflows on `C(62, 31)`.",
        [],
    ),
    "fam_4e02377443ae114b": (
        "exclude",
        "numeric_overflow",
        "`r4_q2_000244`: confirmed 2x in Docker (exit 133) — `balancedTernary(balancedTernaryString(Int.min))` traps with `Int` overflow on final `value *= 3`.",
        [],
    ),
    "fam_5d8d61ed32d50407": (
        "exclude",
        "numeric_overflow",
        "`r4_b3_0011`: confirmed 2x in Docker (exit 133) — `normalize` traps on `last.upperBound + 1` at `Int.max`; linked repair is also a no-op.",
        [],
    ),
    "fam_699d9a0534e34c00": (
        "exclude",
        "contract_contradiction",
        "`r4_q2_000317`: confirmed 2x in Docker (exit 133) — self-contradictory `[,]` spec and parser accepts malformed `[,1]`/`[--1]`; whole-family blocks sibling `r4_q2_000177` (which also overflows `Int.min` literals).",
        [],
    ),
    "fam_71c98fe4b491929a": (
        "exclude",
        "logic_bug",
        "`r4_q2_000415`: confirmed 2x in Docker (exit 133) — returns `2` for `[1,2,3,4]` and `1` for `[0,0,0]`; whole-family blocks clean sibling `r4_q2_000055`.",
        ["r4_q2_000055"],
    ),
    "fam_b45aa2a5604cedc8": (
        "exclude",
        "numeric_overflow",
        "Both siblings (`r4_b3_0024`, `r4_b3_0090`) trap 2x in Docker (exit 133) on `count: maxDeadline + 1` at `deadline == Int.max`; linked repair is also a no-op.",
        [],
    ),
    "fam_c52436416121d090": (
        "exclude",
        "numeric_overflow",
        "`r4_b3_0109`: confirmed 2x in Docker (exit 133) — signed subtraction `nums[maxDeque[0]] - nums[minDeque[0]]` traps on `[-1, Int.max]`; linked repair is also a no-op.",
        [],
    ),
    "fam_cc06aec7fa5c94e7": (
        "exclude",
        "numeric_overflow",
        "`r4_b3_0022`: confirmed 2x in Docker (exit 133) — `facts[n - 1] * n` traps on `n = 21` (`20! * 21` > `Int.max`); linked repair `r4_b3_0022_repair1` failed to fix the overflow.",
        [],
    ),

    # ===================== CONTEXT (66 families, 82 members, 18 repairs) =====================
    # 2 clean context families (3 members, 0 repairs) retained training-only!
    "fam_36467be61fb381e8": (
        "retain_training_only",
        "none",
        "Clean `ByteOrderMarkSanitizer` (`r4_q2_000018`, 0 repairs): protocol `TextSanitizing`, scalar-level BOM/ZWJ rules, and deterministic tests all align; 2x Docker original + boundary probe passed. Failed blind status (`indep_run_nonzero`) recorded.",
        [],
    ),
    "fam_f31ae0ccd9dfb7ef": (
        "retain_training_only",
        "none",
        "Both siblings (`r4_b2_0006` [`indep_pass`] and `r4_b2_0073` [`indep_sol_compile_error`], 0 repairs) passed 2x Docker original + NFD/Unicode boundary probes (`re\\u{0301}sume\\u{0301}` -> `resume`, `XMLParser2HTTP` -> `[\"xml\", \"parser2\", \"http\"]`). Failed blind status on `r4_b2_0073` recorded.",
        [],
    ),
    # 4 context families quarantined (2 no-op repair clean SFT/RL, 1 nonfinite float ambiguity, 1 false-pos static reject with prose/struct minValue ambiguity)
    "fam_02b385112970c631": (
        "quarantine",
        "noop_repair_link",
        "SFT/RL member `r4_b1_0016` passed 2x Docker original + Int.min/Int.max boundary probes cleanly, but linked repair `r4_b1_0016_repair1` is an invalid no-op (`broken_solution == repaired_solution`). Quarantined whole-family pending repair-pair disposition policy.",
        ["r4_b1_0016"],
    ),
    "fam_0dc61b1b1165792c": (
        "quarantine",
        "noop_repair_link",
        "SFT/RL member `r4_b1_0023` passed 2x Docker original + boundary probes cleanly, but linked repair `r4_b1_0023_repair1` is an invalid no-op (`broken_solution == repaired_solution`). Quarantined whole-family pending repair-pair disposition policy.",
        ["r4_b1_0023"],
    ),
    "fam_dafc5e8236febd72": (
        "quarantine",
        "nonfinite_float_risk",
        "`r4_b1_0022`: confirmed 2x in Docker — `.infinity` parcel weight passes `> 0` guard and returns `NaN` when `perKiloRate == 0.0`, plus unstated half-cent rounding mode and no-op repair link `r4_b1_0022_repair1`.",
        [],
    ),
    "fam_73407fe172412103": (
        "quarantine",
        "spec_ambiguity",
        "Static reject on `r4_b2_0051` (`undeclared_initializer`) was a false positive (synthesized memberwise `init(field:)`), but `r4_b2_0051` is quarantined for prose/struct `minValue` mismatch (`1...maxValue` vs `CronField.minValue`), unstated `a/n` step semantics, `*/abc -> .invalidStep(0)`, and no-op repair `r4_b2_0051_repair1`; whole-family blocks clean sibling `r4_b2_0014`.",
        ["r4_b2_0014"],
    ),
    # 16 non-reject context families excluded for confirmed defects
    "fam_077e07280d98f225": (
        "exclude",
        "undeclared_interface",
        "`r4_b1_0036`: tests require unstated JSON root key `\"entries\"` and unstated `LedgerError.invalidEntry` message substrings; solution also has `Int` overflow and non-deterministic `Dictionary` error order.",
        [],
    ),
    "fam_284431e2dfd50ada": (
        "exclude",
        "numeric_overflow",
        "`r4_b2_0151`: confirmed 2x in Docker (exit 133) — `center + radius + 1` traps at `radius == Int.max`, plus ambiguous `around` clamping; whole-family blocks clean sibling `r4_b2_0103`.",
        ["r4_b2_0103"],
    ),
    "fam_30268c509eb44c84": (
        "exclude",
        "undeclared_interface",
        "`r4_b1_0138`: tests call undeclared `mutating func insert(key:value:) throws` absent from TASK, CONTEXT, and ENTRYPOINT; blocks linked repair `r4_b1_0138_repair1`.",
        [],
    ),
    "fam_410dde70b02fd0c4": (
        "exclude",
        "undeclared_interface",
        "`r4_b1_0050`: all tested methods/properties (`insert(_:at:)`, `lookup(_:)`, `prune(subtree:)`, `count`) are undeclared in TASK, CONTEXT, and ENTRYPOINT; blocks no-op repair `r4_b1_0050_repair1`.",
        [],
    ),
    "fam_7cef20c4ea62904b": (
        "exclude",
        "contract_contradiction",
        "`r4_q2_000462`: TASK requires `WebhookDecodeError.unknownKind` on missing `\"kind\"` while tests assert `DecodingError`, plus undeclared properties and unguarded `Double.infinity`.",
        [],
    ),
    "fam_83e94288a78cdd4d": (
        "exclude",
        "concurrency_and_contract_defect",
        "`r4_b2_0045`: `struct` mutated via `mutating func` concurrently across `DispatchQueue` (exclusivity/data race) plus bogus `.invalidTransition` instead of `.taskNotFound`.",
        [],
    ),
    "fam_86caa3e5f0c31e4d": (
        "exclude",
        "numeric_overflow",
        "`r4_b1_0013`: confirmed 2x in Docker (exit 133) — `now + leaseDuration` traps with `UInt64` overflow at `UInt64.max`, plus underspecified `.expired` vs `.notActive` distinction.",
        [],
    ),
    "fam_8bc22f8f77b7c373": (
        "exclude",
        "contract_contradiction_and_undeclared_interface",
        "`r4_b1_0065` contradicts TASK by throwing `.capacityExceeded` on non-zero-capacity full-deque push (blocks no-op repair `r4_b1_0065_repair1`); sibling `r4_b1_0080` requires undeclared `init(capacity: Int? = nil)`.",
        [],
    ),
    "fam_967d088b46186851": (
        "exclude",
        "undeclared_interface",
        "`r4_q2_000349`: tests call undeclared `values`, `value(for:)`, and `thresholds(warningKey:criticalKey:in:)` absent from TASK/CONTEXT/ENTRYPOINT.",
        [],
    ),
    "fam_a8a2015f2a8e2924": (
        "exclude",
        "contract_contradiction",
        "`r4_q2_000354`: TASK requires total cluster count (content + ellipsis) <= `maxClusters`, but solution/tests return `\"…\"` for `maxClusters: 0` and `\"...\"` for `maxClusters: 2`.",
        [],
    ),
    "fam_c28c75687c9b953c": (
        "exclude",
        "contract_contradiction",
        "`r4_b2_0021`: TASK requires throwing mutable subscript (impossible in Swift), while solution/tests return `nil` and leave `MatrixError.invalidDimensions` unused.",
        [],
    ),
    "fam_dcd08bcdd381de80": (
        "exclude",
        "contract_contradiction",
        "`r4_q2_000478`: TASK restricts lowercasing to emails while tests assert lowercased handles, plus unstated whitespace trimming and undeclared `update(_:)` label.",
        [],
    ),
    "fam_ea031a3bdaad8349": (
        "exclude",
        "unstated_behavior",
        "`r4_b1_0058`: tests assert trimming of field names and key/value strings despite TASK restricting trimming to tag pieces.",
        [],
    ),
    "fam_f3d90cbc88056ea5": (
        "exclude",
        "logic_bug",
        "`r4_b1_0089`: confirmed 2x in Docker — `.strict` mode silently accepts `required: true -> false` downgrade, violating TASK's identical-field-set requirement.",
        [],
    ),
    "fam_f55167418dfd71ff": (
        "exclude",
        "undeclared_interface",
        "`r4_q2_000092`: tests assert undeclared property `consumed` absent from TASK, CONTEXT, and ENTRYPOINT.",
        [],
    ),
    "fam_f6a5c046ef872358": (
        "exclude",
        "logic_bug",
        "`r4_q2_000178`: confirmed 2x in Docker — `init(template: \"/a//b\")` silently skips empty segments instead of throwing `RouteError` on adjacent delimiters as required.",
        [],
    ),
    # 44 static-reject context families manually confirmed as exclusions
    "fam_068ede789def27a5": (
        "exclude",
        "missing_failure_assertion",
        "`r4_b2_0124`: confirmed — all 5 error-checking `do/catch` blocks lack failure assertions (silently masking non-overflowing `\"999999999d\"` test) and solution omits 1...9 digit-run check; blocks no-op repair `r4_b2_0124_repair1`.",
        [],
    ),
    "fam_0ee674c012485930": (
        "exclude",
        "undeclared_interface",
        "`r4_q2_000359`: confirmed — tests call undeclared `SortedMultiset(_:)`, `init()`, `insert(_:)`, and `removeOne(_:)`.",
        [],
    ),
    "fam_177f0542149fe105": (
        "exclude",
        "missing_failure_assertion_and_undeclared_interface",
        "Confirmed on both siblings: `r4_q2_000182` lacks failure assertions and calls undeclared `encode(header:payload:)`; `r4_q2_000372` calls undeclared `init(bytes:)`/`readNextChunk()` and contradicts checksum/error spec.",
        [],
    ),
    "fam_18567a92c5fa41a5": (
        "exclude",
        "undeclared_interface",
        "`r4_b2_0032`: confirmed — tests require undeclared `init(config:initial:reduce:)`, `ingest(_:)`, and `allKeys()`.",
        [],
    ),
    "fam_1e39d39b3c3dfd52": (
        "exclude",
        "undeclared_interface",
        "`r4_b1_0004`: confirmed — tests require undeclared `init(equalityFilter:rangeFilter:)` with nil defaults and unstated swapped-case behavior.",
        [],
    ),
    "fam_1e4ed3367ea2173a": (
        "exclude",
        "undeclared_interface",
        "Confirmed on both siblings (`r4_b1_0064` missing `WeightedSelecting` + undeclared `init(elements:totalWeight:)`; `r4_b1_0085` undeclared `add(_:weight:)`/`pick(fraction:)`); blocks 2 linked repairs.",
        [],
    ),
    "fam_20ba3822e05ad8f2": (
        "exclude",
        "undeclared_interface",
        "`r4_b1_0078`: confirmed — undeclared `init(maxDeltasPerKey:)`, `store(_:for:)`, `deltaCount(for:)`, plus prose/protocol throws contradiction.",
        [],
    ),
    "fam_2f34cbe8d581a72d": (
        "exclude",
        "undeclared_interface",
        "`r4_q2_000339`: confirmed — tests require undeclared `init(sink:)`, `currentTotal`, `sentCount`, and `bucket`.",
        [],
    ),
    "fam_2f83b921d56bdc41": (
        "exclude",
        "undeclared_interface",
        "`r4_q2_000296`: confirmed — tests require undeclared `init(policy:)`, `count`, `isEmpty`, `peek(for:)`, and unstated `Bool` return on `push`.",
        [],
    ),
    "fam_37047e6643d32bc7": (
        "exclude",
        "undeclared_interface",
        "`r4_q2_000058`: confirmed — tests require undeclared `SafeDateComponentsRange(start:end:)` and undeclared `start`/`end` properties.",
        [],
    ),
    "fam_387e2922648beef5": (
        "exclude",
        "undeclared_interface",
        "Confirmed on both siblings: `r4_b1_0010` requires undeclared `public init(_:)` on public struct; `r4_b1_0040` calls undeclared `init(_:)`, `patch(against:)`, `apply(_:)`, `.elements` and iterates non-deterministic `Set`/`Dictionary`.",
        [],
    ),
    "fam_3fb721ece724d8a4": (
        "exclude",
        "undeclared_interface",
        "`r4_q2_000302`: confirmed — undeclared `init(window:rule:)`, `attempt(_:)`, `remaining(for:)`, `decide(window:usage:)`, and unstated `retryAfter` formula.",
        [],
    ),
    "fam_4531f31b28f8457d": (
        "exclude",
        "undeclared_interface",
        "Confirmed on both siblings: `r4_b2_0009` calls undeclared `init(_:)`/`.then(_:)` and contradicts prose; `r4_b2_0038` calls undeclared `init(_:)` and restricts `Input == String`.",
        [],
    ),
    "fam_46ec49605f16f674": (
        "exclude",
        "undeclared_interface",
        "`r4_q2_000103`: confirmed — undeclared `init(mode:)`, `isFailed`, `successes`, `failures`, and tests contradict `.failFast` ignore-subsequent prose.",
        [],
    ),
    "fam_4757f76d2667625e": (
        "exclude",
        "undeclared_interface",
        "`r4_b1_0109`: confirmed — tests require undeclared `AnyAccessPolicy` wrapper, `init(_:)`, `evaluate(subject:resource:)`, and `consultedCount`; blocks repair `r4_b1_0109_repair1`.",
        [],
    ),
    "fam_5005f69c7cdc5153": (
        "exclude",
        "undeclared_interface",
        "Confirmed on both siblings (`r4_b2_0020` undeclared `init(maxWeight:priority:weight:)`; `r4_b2_0078` missing failure assertions, undeclared `init`, and wrong `sealCurrent()` order); blocks 2 no-op repairs.",
        [],
    ),
    "fam_53df16f504088de1": (
        "exclude",
        "undeclared_interface",
        "`r4_b1_0042` static `missing_failure_assertion` was a false positive (helper returns `Result`), but `r4_b1_0042` is excluded for undeclared `doc.config` property and uncaught `container(keyedBy:)`; whole-family blocks clean sibling `r4_b1_0169`.",
        ["r4_b1_0169"],
    ),
    "fam_5d90ae623470c0e8": (
        "exclude",
        "undeclared_interface",
        "`r4_q2_000472`: confirmed — undeclared `init()`, `init(_:)`, `count`, `isEmpty`, plus prose `saxpy(a:x:)` vs protocol `saxpy(_:_:)`,",
        [],
    ),
    "fam_611377a627580370": (
        "exclude",
        "undeclared_interface",
        "`r4_q2_000116`: confirmed — undeclared `init(namespace:)`, unspecified associated types, and `store` mutates counter before throwing `.emptyPath`.",
        [],
    ),
    "fam_6c22275fd08188af": (
        "exclude",
        "undeclared_interface",
        "`r4_b1_0055`: confirmed — tests call undeclared `minimumCost(from:to:in:stepLimit:)` absent from TASK, CONTEXT, and ENTRYPOINT.",
        [],
    ),
    "fam_6c8d8e2c94af0772": (
        "exclude",
        "undeclared_interface_and_concurrency_bug",
        "`r4_q2_000258` excluded for undeclared `init(batchSize:)` and broken `struct` + `NSLock` concurrency; whole-family blocks ambiguous sibling `r4_q2_000071`.",
        [],
    ),
    "fam_700e5ba2b3ab8284": (
        "exclude",
        "undeclared_interface",
        "`r4_b1_0006`: confirmed — tests construct undeclared nested `DocumentACLManager.DocumentACL`, call undeclared `init(acls:)`, and assert unstated `.invalidRule`.",
        [],
    ),
    "fam_79a8df2c4adb5bdb": (
        "exclude",
        "undeclared_interface",
        "`r4_q2_000096`: confirmed — tests require undeclared `init(rules:)`, `validate(_:)`, `decodeRules(from:)`, and unstated error payloads.",
        [],
    ),
    "fam_79c583beb8a7a3ff": (
        "exclude",
        "undeclared_interface",
        "`r4_b1_0133`: confirmed — tests require undeclared `SeatReservationEngine(rules:clock:)` absent from `VenueBooking`, ENTRYPOINT, and TASK.",
        [],
    ),
    "fam_7f821a2c9daffc5d": (
        "exclude",
        "undeclared_interface",
        "`r4_b2_0005`: confirmed — tests call undeclared `add(_:by:) throws`, `distinctKeyCount`, and unstated `.negativeIncrement`.",
        [],
    ),
    "fam_822dba7ae3eae2b0": (
        "exclude",
        "undeclared_interface_and_spec_contradiction",
        "`r4_q2_000003`: confirmed — undeclared `init(initialValue:)`, `value`, `apply(_:)`, mutating vs non-mutating contradiction, and always-nil `op as? PatchOp<Any>`.",
        [],
    ),
    "fam_894d34282f0c9c16": (
        "exclude",
        "missing_failure_assertion_and_undeclared_interface",
        "`r4_b2_0015`: confirmed — all 5 error tests lack failure assertions in `do` and call undeclared `TypedEnvReader(_:)`; blocks no-op repair `r4_b2_0015_repair1`.",
        [],
    ),
    "fam_8fd6ab4fb6e7ddad": (
        "exclude",
        "undeclared_interface",
        "Confirmed on both siblings: `r4_q2_000167` undeclared `init(windowSize:tieBreaker:)`, `ingest(_:)`, etc.; `r4_q2_000351` undeclared `init(tieBreaker:)` and uses tieBreaker as primary comparator.",
        [],
    ),
    "fam_902b256e71a16ce2": (
        "exclude",
        "undeclared_interface",
        "`r4_b1_0140`: confirmed — tests call undeclared `set(_:at:column:)`, `init()`, and `subscript(row:column:)`; whole-family blocks clean sibling `r4_b1_0088`.",
        ["r4_b1_0088"],
    ),
    "fam_92764168acde34c4": (
        "exclude",
        "undeclared_interface",
        "`r4_q2_000263`: confirmed — tests require undeclared throwing `StrictPercentageBudget(_:)` with default nil and unstated `.negativeAllocation`; whole-family blocks clean sibling `r4_q2_000383`.",
        ["r4_q2_000383"],
    ),
    "fam_9b2a389054fefb9c": (
        "exclude",
        "undeclared_interface",
        "`r4_q2_000445`: confirmed — undeclared `init(policy:)`, `submit(_:score:)`, `score(for:)`, and `entries` vs `rankedEntries` mismatch.",
        [],
    ),
    "fam_9c7015a126571bbe": (
        "exclude",
        "undeclared_interface_and_spec_contradiction",
        "`r4_b2_0008`: confirmed — tests call undeclared `init(checked:)` contradicting TASK's `init(array:) throws`, plus undeclared `init(head:tail:)`; blocks repair `r4_b2_0008_repair1`.",
        [],
    ),
    "fam_9f4388c4bad408ac": (
        "exclude",
        "undeclared_interface",
        "`r4_b1_0053`: confirmed — tests require undeclared `CacheInvalidationBroker(initialKeys:initialGenerations:)` and default `init()`; blocks no-op repair `r4_b1_0053_repair1`.",
        [],
    ),
    "fam_a083f20a5a2003db": (
        "exclude",
        "undeclared_interface",
        "`r4_q2_000045`: confirmed — tests require undeclared `HistoryStack(initial:maxDepth:)` and unstated `maxDepth == 0` rejection.",
        [],
    ),
    "fam_a880f891fd2dfeec": (
        "exclude",
        "undeclared_interface",
        "`r4_q2_000198`: confirmed — undeclared unlabeled variadic `init(_:)` and unstated `remove(at:) -> Element` return type.",
        [],
    ),
    "fam_bbdbc052da90b429": (
        "exclude",
        "undeclared_interface",
        "`r4_b1_0037`: confirmed — tests require undeclared `FramedEnvelopeCodec(format:)`, `encode(_:)`, and `decode(_:)`; blocks repair `r4_b1_0037_repair1`.",
        [],
    ),
    "fam_be05560216a834ca": (
        "exclude",
        "undeclared_interface",
        "`r4_q2_000309`: confirmed — tests require undeclared `ThresholdEvaluator(priority:threshold:label:)`, `RuleCoordinator(_:)`, and `run(_:trace:)`.",
        [],
    ),
    "fam_db36a7a6b9629dd2": (
        "exclude",
        "undeclared_interface",
        "`r4_q2_000207`: confirmed — tests require undeclared `RollingWindowStats(values:)` absent from `RollingStatsProvider`, ENTRYPOINT, and TASK.",
        [],
    ),
    "fam_e0625ffa20726354": (
        "exclude",
        "undeclared_interface",
        "`r4_q2_000338`: confirmed — tests require undeclared `KeyedDiffCollector(conflictResolver:)` with default closure.",
        [],
    ),
    "fam_e5e1c857ef3b4ed0": (
        "exclude",
        "undeclared_interface_and_spec_contradiction",
        "`r4_q2_000134`: confirmed — entire API undeclared in ENTRYPOINT/TASK and tests contradict prose on `.redundantOverride`.",
        [],
    ),
    "fam_ee6001512985ce41": (
        "exclude",
        "undeclared_interface",
        "`r4_q2_000052`: confirmed — tests require undeclared throwing `BloomFilter(capacity:hashCount:hasher:)` with default `hashCount: 3`, unstated `remove(_:) -> Bool`, and unstated errors.",
        [],
    ),
    "fam_f2efa286b7071e56": (
        "exclude",
        "undeclared_interface",
        "`r4_b2_0018` (`init(leftKeyPath:rightKeyPath:mode:)` + `.anti` contradiction) and `r4_b2_0101` (`init(rows:keyPath:)`, `join(with:rightKeyPath:mode:)`) confirmed defective; whole-family blocks clean sibling `r4_b2_0052` and repair `r4_b2_0052_repair1`.",
        ["r4_b2_0052"],
    ),
    "fam_f9059119bb78c4e1": (
        "exclude",
        "undeclared_interface",
        "`r4_q2_000111`: confirmed — tests require undeclared `ChunkedStreamMerger(sources:)`, `next()`, and `drain()`.",
        [],
    ),
    "fam_fd264b348d2626b8": (
        "exclude",
        "undeclared_interface",
        "`r4_b1_0117`: confirmed — tests call undeclared throwing `DecimalInvoice(lines:taxRate:discount:)`.",
        [],
    ),
}


def materialize_training_audit(
    *,
    base: Path = BASE,
    out_dir: Path = AUDIT_DIR,
    docker_probes_path: Path | None = None,
    check_overlaps: bool = True,
) -> dict[str, Any]:
    """Verify Checkpoint 9 control, apply all 85 family dispositions, check zero leakage,
    and write checksummed audit evidence under `data/synth/round4/checkpoint9_training_audit/`."""
    ov = validate_checkpoint9_decision_overlay(base=base, check_overlaps=check_overlaps)
    pending_fams = ov["pending_families"]
    pending_repairs = ov["pending_repairs"]
    pending_fids = sorted(fam["family_id"] for fam in pending_fams)

    if set(FAMILY_DISPOSITIONS) != set(pending_fids):
        missing = sorted(set(pending_fids) - set(FAMILY_DISPOSITIONS))
        extra = sorted(set(FAMILY_DISPOSITIONS) - set(pending_fids))
        raise ValueError(f"FAMILY_DISPOSITIONS coverage mismatch: missing={missing}, extra={extra}")

    repairs_by_fid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rep in pending_repairs:
        repairs_by_fid[rep["family_id"]].append(rep)

    sev_order = {"pass": 0, "review": 1, "reject": 2}
    family_rows: list[dict[str, Any]] = []
    member_rows: list[dict[str, Any]] = []
    repair_rows: list[dict[str, Any]] = []
    new_flags: list[dict[str, Any]] = []

    by_track_fam_dec: Counter[tuple[str, str]] = Counter()
    by_track_mem_dec: Counter[tuple[str, str]] = Counter()
    noop_repairs_count = 0

    for fam in sorted(pending_fams, key=lambda f: (f["track"], f["family_id"])):
        fid = fam["family_id"]
        track = fam["track"]
        f_dec, defect_cls, reason, blocked_clean = FAMILY_DISPOSITIONS[fid]
        if f_dec not in ("retain_training_only", "quarantine", "exclude"):
            raise ValueError(f"Invalid family decision {f_dec!r} for {fid}")
        by_track_fam_dec[(track, f_dec)] += 1

        worst = "pass"
        mids: list[str] = []
        for m in sorted(fam["members"], key=lambda x: x["id"]):
            mid = m["id"]
            mids.append(mid)
            gate = check_sft_record(m)
            if sev_order[gate.status] > sev_order[worst]:
                worst = gate.status
            by_track_mem_dec[(track, f_dec)] += 1
            member_rows.append({
                "id": mid,
                "family_id": fid,
                "track": track,
                "category": m.get("category"),
                "batch_id": m.get("batch_id"),
                "source_sha256": fingerprint(m),
                "independently_verified": bool(m.get("independently_verified")),
                "independent_status": m.get("independent_status"),
                "repaired": bool(m.get("repaired")),
                "train_only": bool(m.get("train_only")),
                "static_gate_status": gate.status,
                "family_decision": f_dec,
                "defect_class": defect_cls,
                "blocked_clean_sibling": mid in blocked_clean,
                "reason": reason,
            })

        reps = sorted(repairs_by_fid.get(fid, []), key=lambda x: x["id"])
        for rep in reps:
            bs = (rep.get("broken_solution") or "").strip()
            rs = (rep.get("repaired_solution") or "").strip()
            is_noop = bs == rs
            if is_noop:
                noop_repairs_count += 1
            repair_rows.append({
                "id": rep["id"],
                "parent_id": rep.get("parent_id"),
                "family_id": fid,
                "track": rep.get("track"),
                "failure_status": rep.get("failure_status"),
                "noop_identical_solution": is_noop,
                "parent_family_decision": f_dec,
                "repair_decision": "exclude" if f_dec == "exclude" else "quarantine",
                "note": (
                    "Invalid no-op repair pair (broken_solution == repaired_solution; test-only pilot fix)."
                    if is_noop
                    else f"Parent family {fid} excluded ({defect_cls})."
                ),
            })

        if f_dec in ("exclude", "quarantine"):
            new_flags.append({
                "id": mids[0],
                "family_id": fid,
                "decision": f_dec,
            })

        family_rows.append({
            "family_id": fid,
            "track": track,
            "member_ids": mids,
            "member_count": len(mids),
            "repair_ids": [r["id"] for r in reps],
            "repair_count": len(reps),
            "worst_static_gate_status": worst,
            "family_decision": f_dec,
            "defect_class": defect_cls,
            "blocked_clean_siblings": blocked_clean,
            "reason": reason,
        })

    # Recompute conservative inventory after applying the 85-family training audit overlay
    combined_flags = list(ov["all_conservative_flags"]) + new_flags
    kept_after, summary_after = review_families(ov["all_families"], combined_flags)

    # Assert holdout eligibility is 100% unchanged (75 algo / 51 context) and exact survivor digests match!
    if summary_after["eligible"] != {"algo_unit": 75, "context_unit": 51}:
        raise ValueError(f"Holdout eligibility changed during training audit: {summary_after['eligible']}")
    surv_algo_after = _id_list_sha256(
        sorted(f["family_id"] for f in kept_after if f["track"] == "algo_unit" and f["eligible_for_holdout"])
    )
    surv_ctx_after = _id_list_sha256(
        sorted(f["family_id"] for f in kept_after if f["track"] == "context_unit" and f["eligible_for_holdout"])
    )
    if surv_algo_after != SURVIVING_75_ALGO_FAMILIES_SHA256 or surv_ctx_after != SURVIVING_51_CTX_FAMILIES_SHA256:
        raise ValueError("Surviving holdout-eligible family digests changed during training audit!")

    # Verify all 3 earlier Batch 2/3 retains are preserved
    kept_mids = {m["id"] for f in kept_after for m in f["members"]}
    if not PRIOR_BATCH23_RETAIN_IDS.issubset(kept_mids):
        raise ValueError("Prior Batch 2/3 retain IDs were not preserved!")

    # Whole-family filtering across SFT, RL, and repairs
    kept_fids = {f["family_id"] for f in kept_after}
    blocked_fids = {f["family_id"] for f in ov["all_families"]} - kept_fids
    filtered = filter_blocked_records(
        ov["pairs"]["sft"], ov["pairs"]["rl"], ov["pairs"]["repairs"], blocked_fids
    )
    check_pairs(**filtered)
    if any(r["family_id"] in blocked_fids for k in ("sft", "rl", "repairs") for r in filtered[k]):
        raise ValueError("Blocked family leaked into post-audit filtered records!")
    if check_overlaps:
        _audit_overlaps(ov["pairs"]["sft"])

    # Per-track usable breakdown (holdout-eligible vs training-only)
    usable_breakdown: dict[str, dict[str, int]] = {
        "algo_unit": {"eligible_families": 0, "eligible_rows": 0, "train_only_families": 0, "train_only_rows": 0},
        "context_unit": {"eligible_families": 0, "eligible_rows": 0, "train_only_families": 0, "train_only_rows": 0},
    }
    for fam in kept_after:
        t = fam["track"]
        if fam["eligible_for_holdout"]:
            usable_breakdown[t]["eligible_families"] += 1
            usable_breakdown[t]["eligible_rows"] += len(fam["members"])
        else:
            usable_breakdown[t]["train_only_families"] += 1
            usable_breakdown[t]["train_only_rows"] += len(fam["members"])

    # Write checksummed evidence under out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    fam_path = out_dir / "training_audit_families.jsonl"
    mem_path = out_dir / "training_audit_members.jsonl"
    rep_path = out_dir / "training_audit_repairs.jsonl"
    fam_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in family_rows), encoding="utf-8")
    mem_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in member_rows), encoding="utf-8")
    rep_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in repair_rows), encoding="utf-8")

    probe_records: list[dict[str, Any]] = []
    if docker_probes_path is not None and docker_probes_path.exists():
        probe_records = json.loads(docker_probes_path.read_text(encoding="utf-8"))
        probe_path = out_dir / "training_audit_docker_probes.jsonl"
        probe_path.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in probe_records), encoding="utf-8"
        )

    summary = {
        "checkpoint9_manifest_sha256": ov["checkpoint9_snapshot"]["manifest_sha256"],
        "batch9_decision_sha256": ov["decision_sha256"],
        "pending_input": {
            "families": len(family_rows),
            "members": len(member_rows),
            "repair_links": len(repair_rows),
            "family_ids_sha256": PENDING_85_FAMILIES_SHA256,
            "member_ids_sha256": PENDING_108_MEMBERS_SHA256,
        },
        "audit_dispositions_families": {
            f"{k[0]}:{k[1]}": v for k, v in sorted(by_track_fam_dec.items())
        },
        "audit_dispositions_members": {
            f"{k[0]}:{k[1]}": v for k, v in sorted(by_track_mem_dec.items())
        },
        "repair_audit": {
            "total_pending_repairs": len(repair_rows),
            "noop_identical_solution": noop_repairs_count,
            "excluded_parent_non_noop": len(repair_rows) - noop_repairs_count,
            "usable_repairs_after_audit": len(filtered["repairs"]),
        },
        "docker_probes_verified": len(probe_records),
        "post_audit_conservative": summary_after,
        "post_audit_filtered_counts": {
            "sft": len(filtered["sft"]),
            "rl": len(filtered["rl"]),
            "repairs": len(filtered["repairs"]),
        },
        "post_audit_usable_breakdown": usable_breakdown,
        "prior_batch23_retains_preserved": sorted(PRIOR_BATCH23_RETAIN_IDS),
        "surviving_75_algo_families_sha256": surv_algo_after,
        "surviving_51_context_families_sha256": surv_ctx_after,
        "zero_blocked_leakage": True,
        "zero_public_v3_overlaps": bool(check_overlaps),
    }
    sum_path = out_dir / "training_audit_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    manifest: dict[str, str] = {}
    for p in sorted(out_dir.iterdir()):
        if p.is_file() and p.name != "sha256.json":
            manifest[p.name] = file_sha256(p)
    manifest_path = out_dir / "sha256.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    summary["audit_manifest_sha256"] = file_sha256(manifest_path)
    return summary


def validate_training_audit(
    *,
    base: Path = BASE,
    audit_dir: Path = AUDIT_DIR,
) -> dict[str, Any]:
    """Fail-closed verifier for the saved Checkpoint 9 training supply audit layer."""
    manifest_path = audit_dir / "sha256.json"
    if not manifest_path.exists():
        raise ValueError(f"Missing training audit manifest: {manifest_path}")
    manifest: dict[str, str] = read(manifest_path)
    required = {
        "training_audit_families.jsonl",
        "training_audit_members.jsonl",
        "training_audit_repairs.jsonl",
        "training_audit_docker_probes.jsonl",
        "training_audit_summary.json",
    }
    if not required.issubset(set(manifest)):
        raise ValueError(f"Missing required audit files in manifest: {sorted(required - set(manifest))}")
    for rel, expected_sha in sorted(manifest.items()):
        fp = audit_dir / rel
        if not fp.exists() or file_sha256(fp) != expected_sha:
            raise ValueError(f"Training audit checksum mismatch for {rel}")

    fams = _read_jsonl(audit_dir / "training_audit_families.jsonl")
    mems = _read_jsonl(audit_dir / "training_audit_members.jsonl")
    reps = _read_jsonl(audit_dir / "training_audit_repairs.jsonl")
    probes = _read_jsonl(audit_dir / "training_audit_docker_probes.jsonl")
    summary = read(audit_dir / "training_audit_summary.json")

    if len(fams) != 85 or len(mems) != 108 or len(reps) != 31:
        raise ValueError(f"Unexpected audit counts: {len(fams)}/{len(mems)}/{len(reps)}")
    if _id_list_sha256(sorted(r["family_id"] for r in fams)) != PENDING_85_FAMILIES_SHA256:
        raise ValueError("Audited family IDs digest mismatch")
    if _id_list_sha256(sorted(r["id"] for r in mems)) != PENDING_108_MEMBERS_SHA256:
        raise ValueError("Audited member IDs digest mismatch")
    if not all(p.get("matched") is True for p in probes):
        raise ValueError("One or more saved Docker probes did not match expected outcome")

    ov = validate_checkpoint9_decision_overlay(base=base, check_overlaps=False)
    # Recompute inventory from saved family dispositions and confirm exact match with summary
    audit_flags = [
        {"id": r["member_ids"][0], "family_id": r["family_id"], "decision": r["family_decision"]}
        for r in fams
        if r["family_decision"] in ("exclude", "quarantine")
    ]
    kept_after, summary_after = review_families(ov["all_families"], list(ov["all_conservative_flags"]) + audit_flags)
    if summary_after != summary["post_audit_conservative"]:
        raise ValueError("Replayed post-audit conservative summary differs from saved training_audit_summary.json")
    if summary_after["eligible"] != {"algo_unit": 75, "context_unit": 51}:
        raise ValueError("Holdout eligibility altered in saved training audit")

    kept_fids = {f["family_id"] for f in kept_after}
    blocked_fids = {f["family_id"] for f in ov["all_families"]} - kept_fids
    filtered = filter_blocked_records(
        ov["pairs"]["sft"], ov["pairs"]["rl"], ov["pairs"]["repairs"], blocked_fids
    )
    check_pairs(**filtered)
    if (
        len(filtered["sft"]) != summary["post_audit_filtered_counts"]["sft"]
        or len(filtered["rl"]) != summary["post_audit_filtered_counts"]["rl"]
        or len(filtered["repairs"]) != summary["post_audit_filtered_counts"]["repairs"]
    ):
        raise ValueError("Filtered pair counts mismatch in saved training audit")

    return {
        "manifest_sha256": file_sha256(manifest_path),
        "verified_files": len(manifest),
        "post_audit_conservative": summary_after,
        "post_audit_filtered_counts": summary["post_audit_filtered_counts"],
        "post_audit_usable_breakdown": summary["post_audit_usable_breakdown"],
        "docker_probes_verified": len(probes),
    }


if __name__ == "__main__":
    import sys

    if "--materialize" in sys.argv:
        probes_arg = None
        if "--probes" in sys.argv:
            idx = sys.argv.index("--probes")
            probes_arg = Path(sys.argv[idx + 1])
        res = materialize_training_audit(docker_probes_path=probes_arg, check_overlaps=True)
        print(json.dumps(res, indent=2))
    else:
        print(json.dumps(validate_training_audit(), indent=2))
