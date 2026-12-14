"""Round 4-only revised prompts and reusable offline quality gate on parsed tasks.

Preserves Round 3 prompts (`data_gen/round3_deepseek_synth.py`), historical inputs,
and historical launchers completely untouched.

Placement in future Round 4 synthesis (`process_one_r4_queue_item`):
    parse -> dedup (public + v3 + r4) -> offline quality gate -> Docker -> blind verify

Outcomes:
  - ``pass``: no static defect or risk detected; proceed to Docker verification.
  - ``reject``: definite static contract/test/disclosure failure; skip Docker and blind
    verification immediately (preserving duplicate accounting since dedup ran first).
  - ``review``: uncertain boundary/contract risk; kept separate for review without
    treating as a definite rejection.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
from typing import Any

from data_gen.round3_deepseek_synth import TRIVIAL_ASSERT_RE

# ---------------------------------------------------------------------------
# Round 4-Only Revised System Prompts (never modifies Round 3 prompts)
# ---------------------------------------------------------------------------

R4_TRACK_A_SYSTEM_PROMPT = """You are a principal Swift 6.4 engineer creating self-contained, compiler-verified Swift programming problems for Linux Foundation (`swiftc -swift-version 5 -Onone`).

STRICT REQUIREMENTS:
1. Linux Foundation ONLY: use only Swift standard library and `Foundation` (already imported by the harness). NEVER import or mention UIKit, SwiftUI, AppKit, Combine, XCTest, Darwin, CoreGraphics, or Apple-only APIs.
2. Output EXACTLY these five sections in order (no extra markdown headings or commentary outside them):
===TASK===
(3-5 precise, self-contained sentences specifying:
 - every callable signature the caller/tests will invoke that is not already in ===CONTEXT===, including exact initializer signatures, argument labels (or unlabeled `_`), default parameter values, `throws` vs failable `init?`, and concrete `associatedtype` bindings when applicable;
 - exact behavior, tie-breaking, and error precedence order whenever multiple error conditions can hold simultaneously;
 - explicit input domain, numeric overflow policy (e.g. exact domain bounds, saturating, throwing, or overflow-free intermediate arithmetic), non-finite floating-point (`NaN`/`.infinity`) policy if `Double`/`Float` is used, empty-collection behavior, and Unicode/whitespace rules.)
===CONTEXT===
```swift
(Pre-existing declarations: 1-3 protocols, enums, structs, error types, or helper declarations that already exist in scope. MUST be non-empty. Include every required `init(...)` signature with exact labels and defaults in the protocol or ===TASK===.)
```
===ENTRYPOINT===
```swift
(ONLY the single top-level declaration header to implement, e.g. `struct RateLimiter: PolicyChecker` or `final class EventRouter<Event: Hashable>` or `extension Array where Element: Comparable`. NEVER include `{ ... }` implementation bodies, stored properties, or method code in ===ENTRYPOINT===.)
```
===SOLUTION===
```swift
(Complete, clean, idiomatic Swift implementation matching ===ENTRYPOINT=== and using ===CONTEXT===. NEVER redeclare any protocol, enum, struct, class, actor, or typealias from ===CONTEXT===. NEVER include `assert(...)`, `print(...)`, or test code inside ===SOLUTION===. Validate all inputs before mutating or performing overflow-prone arithmetic; guard `NaN`/`.infinity` and signed-integer extrema (`Int.min`/`Int.max`) according to ===TASK===.)
```
===TESTS===
```swift
(6-10 thorough top-level `assert(...)` statements verifying normal cases, boundary/empty cases, error throwing, and tricky edge cases.
 - NEVER call any initializer, argument label, default argument, or method on the target type that was not explicitly declared in ===CONTEXT===, ===ENTRYPOINT===, or ===TASK===.
 - NEVER use vacuous assertions (`assert(true)`, `|| true`, or tautological `x == x` self-equality).
 - Every `do { try ... } catch` testing a throwing call MUST include an explicit failure assertion (`assert(false, ...)` or `assertionFailure(...)`) immediately after the throwing call inside `do`, or assert a boolean flag set in `catch`.
 - NEVER subscript a `String` using a `String.Index` or `Range<String.Index>` produced from a different `String`.
 - NEVER redeclare anything from ===CONTEXT=== or ===SOLUTION===. NEVER use XCTest.)
```
3. Swift compilation precision:
   - Never index `String` with `Int`; use `Array(str)`, `String.Index`, or `str.unicodeScalars`.
   - Be explicit with `Double`/`Int` conversions, `Substring` -> `String(...)`, and `Optional` unwrapping.
   - If conforming a struct to a protocol with mutating methods, mark them `mutating`.
   - Keep code concise and idiomatic; make all test assertions deterministic and mathematically exact."""

R4_TRACK_B_SYSTEM_PROMPT = """You are a principal Swift 6.4 algorithms engineer creating self-contained, compiler-verified algorithmic Swift function challenges for Linux Foundation (`swiftc -swift-version 5 -Onone`).

STRICT REQUIREMENTS:
1. Linux Foundation ONLY: use only Swift standard library and `Foundation` (already imported by the harness). NEVER import UIKit, SwiftUI, AppKit, Combine, XCTest, or Darwin.
2. Output EXACTLY these five sections in order (no extra commentary outside them):
===TASK===
(3-5 precise sentences describing:
 - exact function behavior, parameter constraints, return format, and tie-breaking rules;
 - explicit input domain and integer overflow policy (e.g. explicit parameter bounds guaranteeing no overflow, saturating to `Int.max`/`Int.min`, or exact overflow-safe intermediate arithmetic when the return value is representable in `Int`);
 - explicit edge-case rules for empty/single-element inputs, negative/zero values, duplicates, non-finite floats (if any), and invalid inputs.)
===CONTEXT===
NONE
===ENTRYPOINT===
```swift
(ONLY the single top-level Swift function signature header with full parameter labels, defaults, `throws` if any, and return type, e.g. `func longestBalancedSlice(_ nums: [Int]) -> Int`. NEVER include `{ ... }` implementation body.)
```
===SOLUTION===
```swift
(Complete, clean, efficient Swift function implementation matching ===ENTRYPOINT===. You may define private/nested helper functions if needed, but NEVER include `assert(...)`, `print(...)`, or test code inside ===SOLUTION===. Avoid wrapping operators (`&+`, `&-`, `&*`) unless explicitly specified; guard signed-integer extrema (`Int.min`/`Int.max`) and validate inputs before arithmetic.)
```
===TESTS===
```swift
(8-12 rigorous top-level `assert(...)` statements testing normal cases, empty/single-element inputs, negative/zero values, duplicates, boundary values, and tricky corner cases.
 - NEVER use vacuous assertions (`assert(true)`, `|| true`, or tautological `x == x`).
 - Every `do { try ... } catch` testing a throwing call MUST include `assert(false, ...)` or `assertionFailure(...)` inside `do` (or assert a boolean flag set in `catch`).
 - NEVER redeclare the function. NEVER use XCTest.)
```
3. Swift compilation precision:
   - Never index `String` with `Int`; convert via `Array(s)` or use `String.Index`.
   - Watch Swift `Character` vs `String`, `ArraySlice` indexing (convert with `Array(...)`), explicit `Double(x)` / `Int(x)` casts, and `0..<n` range safety when `n == 0`.
   - Double-check every single test assertion by hand so 100% of assertions are mathematically exact."""


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GateFinding:
    rule: str
    severity: str  # "reject" or "review"
    defect_class: str
    detail: str


@dataclass
class QualityGateResult:
    status: str  # "pass", "reject", or "review"
    findings: list[GateFinding] = field(default_factory=list)

    @property
    def reject_reasons(self) -> list[str]:
        return [f"{f.rule}: {f.detail}" for f in self.findings if f.severity == "reject"]

    @property
    def review_reasons(self) -> list[str]:
        return [f"{f.rule}: {f.detail}" for f in self.findings if f.severity == "review"]

    @property
    def defect_classes(self) -> list[str]:
        return sorted({f.defect_class for f in self.findings})

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "defect_classes": self.defect_classes,
            "reject_count": sum(1 for f in self.findings if f.severity == "reject"),
            "review_count": sum(1 for f in self.findings if f.severity == "review"),
            "findings": [asdict(f) for f in self.findings],
        }


# ---------------------------------------------------------------------------
# Helpers: Swift-aware stripping, parsing, and balanced argument splitting
# ---------------------------------------------------------------------------

_FENCE_RE = re.compile(r"^\s*```(?:swift)?\s*|\s*```\s*$", re.S | re.I)
_SWIFT_STD_METHODS = frozenset({
    "append", "insert", "remove", "removeAll", "removeFirst", "removeLast",
    "contains", "firstIndex", "lastIndex", "index", "count", "isEmpty",
    "first", "last", "min", "max", "map", "compactMap", "flatMap", "filter",
    "reduce", "forEach", "sorted", "reversed", "prefix", "suffix", "dropFirst",
    "dropLast", "enumerated", "joined", "split", "startIndex", "endIndex",
    "distance", "formIndex", "makeIterator", "next", "encode", "decode",
    "description", "debugDescription", "hash", "hashValue",
})


def strip_fences(text: str) -> str:
    s = (text or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_-]*\s*\n?", "", s)
        s = re.sub(r"\n?```\s*$", "", s)
    return s.strip()


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", "", strip_fences(text))


def _strip_comments_and_strings(code: str, *, keep_strings: bool = False) -> str:
    """Mask Swift // and /* */ comments and optionally string literals, preserving newlines."""
    out: list[str] = []
    i = 0
    n = len(code)
    block_depth = 0
    in_str = False
    while i < n:
        ch = code[i]
        nxt = code[i + 1] if i + 1 < n else ""
        if block_depth > 0:
            if ch == "/" and nxt == "*":
                block_depth += 1
                out.append("  ")
                i += 2
            elif ch == "*" and nxt == "/":
                block_depth -= 1
                out.append("  ")
                i += 2
            else:
                out.append("\n" if ch == "\n" else " ")
                i += 1
            continue
        if in_str:
            if ch == "\\" and i + 1 < n:
                out.append(code[i : i + 2] if keep_strings else "  ")
                i += 2
                continue
            if ch == '"':
                in_str = False
                out.append('"' if keep_strings else " ")
                i += 1
                continue
            out.append(ch if (keep_strings or ch == "\n") else " ")
            i += 1
            continue
        if ch == "/" and nxt == "/":
            while i < n and code[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if ch == "/" and nxt == "*":
            block_depth = 1
            out.append("  ")
            i += 2
            continue
        if ch == '"':
            in_str = True
            out.append('"' if keep_strings else " ")
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _find_matching_delim(text: str, start: int, open_ch: str, close_ch: str) -> int:
    """Return index of matching close_ch for open_ch at start, or -1."""
    depth = 0
    in_str = False
    i = start
    n = len(text)
    while i < n:
        ch = text[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
        elif ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def _split_top_level_commas(text: str) -> list[str]:
    """Split a Swift parameter or argument list on top-level commas."""
    parts: list[str] = []
    buf: list[str] = []
    depth_p = depth_b = depth_c = depth_a = 0
    in_str = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if in_str:
            buf.append(ch)
            if ch == "\\" and i + 1 < n:
                buf.append(text[i + 1])
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            buf.append(ch)
        elif ch == "(":
            depth_p += 1
            buf.append(ch)
        elif ch == ")":
            depth_p = max(0, depth_p - 1)
            buf.append(ch)
        elif ch == "[":
            depth_b += 1
            buf.append(ch)
        elif ch == "]":
            depth_b = max(0, depth_b - 1)
            buf.append(ch)
        elif ch == "{":
            depth_c += 1
            buf.append(ch)
        elif ch == "}":
            depth_c = max(0, depth_c - 1)
            buf.append(ch)
        elif ch == "<" and depth_c == 0 and depth_p == 0 and depth_b == 0:
            # Only treat '<' as a generic parameter bracket when immediately following an identifier (e.g. `Foo<A, B>`)
            if i > 0 and (text[i - 1].isalnum() or text[i - 1] == "_"):
                depth_a += 1
            buf.append(ch)
        elif ch == ">" and depth_a > 0 and depth_c == 0:
            depth_a -= 1
            buf.append(ch)
        elif ch == "," and depth_p == 0 and depth_b == 0 and depth_c == 0 and depth_a == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def extract_sections_from_user_prompt(user_prompt: str, track: str) -> tuple[str, str, str]:
    """Extract (task, context, entrypoint) from a formatted SFT user prompt."""
    text = user_prompt or ""
    task = ""
    ctx = "NONE"
    entry = ""
    if track == "context_unit":
        m_task = re.search(r"Task:\s*(.*?)(?:\n\s*These declarations already exist|\Z)", text, re.S)
        if m_task:
            task = m_task.group(1).strip()
        m_ctx = re.search(
            r"These declarations already exist[^\n]*:\s*```swift\s*(.*?)\s*```", text, re.S
        )
        if m_ctx:
            ctx = m_ctx.group(1).strip()
        m_entry = re.search(
            r"Implement this declaration:\s*```swift\s*(.*?)\s*```", text, re.S
        )
        if m_entry:
            entry = m_entry.group(1).strip()
    else:
        m_task = re.search(r"Task:\s*(.*?)(?:\n\s*Signature:|\n\s*Implement this|\Z)", text, re.S)
        if m_task:
            task = m_task.group(1).strip()
        m_entry = re.search(
            r"(?:Signature|Implement this declaration):\s*```swift\s*(.*?)\s*```", text, re.S
        )
        if m_entry:
            entry = m_entry.group(1).strip()
    return task, ctx, entry


def _extract_target_type(entrypoint: str) -> tuple[str | None, str | None, list[str]]:
    """Return (kind, type_name, conformed_protocols) from entrypoint header."""
    ep = strip_fences(entrypoint)
    # Remove leading attributes/modifiers
    ep_clean = re.sub(r"^(?:@\w+(?:\([^)]*\))?\s+|public\s+|internal\s+|final\s+|indirect\s+)*", "", ep)
    m = re.match(r"\b(struct|class|actor|enum|extension)\s+([A-Za-z_]\w*)", ep_clean)
    if not m:
        return None, None, []
    kind, name = m.group(1), m.group(2)
    # Extract header before '{' or 'where'
    header = ep_clean.split("{", 1)[0]
    # Remove generic parameter list <...> after name
    after_name = header[m.end() :]
    if after_name.lstrip().startswith("<"):
        lt = after_name.find("<")
        gt = _find_matching_delim(after_name, lt, "<", ">")
        if gt != -1:
            after_name = after_name[gt + 1 :]
    after_name = re.split(r"\bwhere\b", after_name, maxsplit=1)[0]
    protos: list[str] = []
    if ":" in after_name:
        clause = after_name.split(":", 1)[1]
        for raw_p in clause.split(","):
            p = raw_p.strip().split("<", 1)[0].strip()
            if p and re.match(r"^[A-Za-z_]\w*$", p):
                protos.append(p)
    return kind, name, protos


def _parse_init_params(param_str: str) -> list[tuple[str, bool]]:
    """Parse Swift init parameter list into [(external_label, has_default), ...]."""
    if not param_str.strip():
        return []
    params: list[tuple[str, bool]] = []
    for part in _split_top_level_commas(param_str):
        if not part:
            continue
        has_default = "=" in part
        before_colon = part.split(":", 1)[0].strip()
        # Strip leading attributes or modifiers
        before_colon = re.sub(r"@\w+(?:\([^)]*\))?\s*", "", before_colon).strip()
        tokens = before_colon.split()
        if not tokens:
            continue
        ext_label = tokens[0]
        params.append((ext_label, has_default))
    return params


def _extract_protocol_and_type_bodies(context: str) -> dict[str, tuple[str, str]]:
    """Map declaration name -> (kind, body_text) for top-level types/protocols in context."""
    clean = _strip_comments_and_strings(context, keep_strings=True)
    result: dict[str, tuple[str, str]] = {}
    for m in re.finditer(
        r"\b(protocol|struct|class|actor|enum|extension)\s+([A-Za-z_]\w*)[^{]*\{",
        clean,
    ):
        kind, name = m.group(1), m.group(2)
        brace_idx = m.end() - 1
        end_idx = _find_matching_delim(clean, brace_idx, "{", "}")
        if end_idx != -1:
            body = clean[brace_idx + 1 : end_idx]
            if name in result:
                result[name] = (result[name][0], result[name][1] + "\n" + body)
            else:
                result[name] = (kind, body)
    return result


def _extract_declared_inits_from_body(body: str) -> list[tuple[list[tuple[str, bool]], bool, bool]]:
    """Return list of (params, is_failable, is_throwing) from a protocol/type body."""
    inits: list[tuple[list[tuple[str, bool]], bool, bool]] = []
    for m in re.finditer(r"\binit([?!]?)\s*\(", body):
        failable = m.group(1) in ("?", "!")
        open_idx = m.end() - 1
        close_idx = _find_matching_delim(body, open_idx, "(", ")")
        if close_idx == -1:
            continue
        param_str = body[open_idx + 1 : close_idx]
        tail = body[close_idx + 1 : close_idx + 40]
        throws = bool(re.match(r"\s*(?:re)?throws\b", tail))
        inits.append((_parse_init_params(param_str), failable, throws))
    return inits


def _extract_declared_inits_from_task(task: str, target_name: str) -> list[tuple[list[tuple[str, bool]], bool, bool]]:
    """Extract explicit init(...) or TargetName(...) signatures stated in task prose."""
    inits: list[tuple[list[tuple[str, bool]], bool, bool]] = []
    # Match `init(...)` or `init?(...)` with Swift parameter declarations or selector labels
    for m in re.finditer(r"\binit([?!]?)\s*\(([^)\n]{0,200})\)", task):
        failable = m.group(1) in ("?", "!")
        inner = m.group(2).strip()
        tail = task[m.end() : m.end() + 25]
        throws = bool(re.match(r"\s*(?:re)?throws\b", tail))
        if not inner:
            inits.append(([], failable, throws))
        elif ":" in inner and "," not in inner and re.fullmatch(r"(?:[A-Za-z_]\w*:)+", inner.replace(" ", "")):
            # Selector notation like init(quotas:allowedEvents:tenantTiers:) or init(_:)
            labels = [lbl for lbl in inner.replace(" ", "").split(":") if lbl]
            inits.append(([(lbl, False) for lbl in labels], failable, throws))
        else:
            inits.append((_parse_init_params(inner), failable, throws))

    # Also match explicit TargetName(label: ...) or TargetName(_:...) in backticks in task prose
    pat = re.compile(rf"`{re.escape(target_name)}(?:<[^`>]+>)?\(([^)`\n]{{0,200}})\)`")
    for m in pat.finditer(task):
        inner = m.group(1).strip()
        if not inner:
            inits.append(([], False, False))
        elif ":" in inner and "," not in inner and re.fullmatch(r"(?:[A-Za-z_]\w*:)+", inner.replace(" ", "")):
            labels = [lbl for lbl in inner.replace(" ", "").split(":") if lbl]
            inits.append(([(lbl, False) for lbl in labels], False, False))
        else:
            inits.append((_parse_init_params(inner), False, False))
    return inits


def _extract_struct_memberwise_init(body: str) -> list[tuple[str, bool]] | None:
    """If a struct in context has stored properties and no explicit init, derive memberwise labels."""
    if re.search(r"\binit[?!]?\s*\(", body):
        return None
    params: list[tuple[str, bool]] = []
    for line in body.splitlines():
        s = line.strip()
        if not s or s.startswith(("func ", "static ", "typealias ", "enum ", "struct ", "case ")):
            continue
        # Stored property: let/var name: Type [= default] (not computed `{ ... }`)
        m = re.match(r"^(?:public\s+|internal\s+|private\s+)?(?:let|var)\s+([A-Za-z_]\w*)\s*:\s*([^={]+)(?:=.*)?$", s)
        if m and "{" not in s:
            has_def = "=" in s
            params.append((m.group(1), has_def))
    return params if params else None


def _call_matches_init(call_labels: list[str], init_params: list[tuple[str, bool]]) -> bool:
    """Return True if a call's argument labels can bind to init_params (respecting defaults)."""
    i = 0
    for lbl, has_default in init_params:
        if i < len(call_labels) and call_labels[i] == lbl:
            i += 1
        elif has_default:
            continue
        else:
            return False
    return i == len(call_labels)


def _extract_test_calls_for_type(tests: str, target_name: str) -> list[tuple[list[str], bool, str]]:
    """Return list of (arg_labels, has_try_prefix, raw_call) for TargetName(...) calls in tests."""
    clean = _strip_comments_and_strings(tests, keep_strings=True)
    calls: list[tuple[list[str], bool, str]] = []
    pat = re.compile(rf"(?<![A-Za-z0-9_.]){re.escape(target_name)}\s*(?:<[^>]+>)?\s*\(")
    for m in pat.finditer(clean):
        # Skip type declarations or `.self`
        prefix = clean[max(0, m.start() - 30) : m.start()]
        if re.search(r"\b(?:struct|class|actor|enum|extension|protocol|typealias)\s+$", prefix):
            continue
        open_idx = m.end() - 1
        close_idx = _find_matching_delim(clean, open_idx, "(", ")")
        if close_idx == -1:
            continue
        arg_str = clean[open_idx + 1 : close_idx].strip()
        raw_call = clean[m.start() : close_idx + 1]
        has_try = bool(re.search(r"\btry[?!]?\s+$", prefix))
        if not arg_str:
            labels: list[str] = []
        else:
            labels = []
            for arg in _split_top_level_commas(arg_str):
                # Check for leading `label:` outside nested parens/brackets/closures
                lm = re.match(r"^([A-Za-z_]\w*)\s*:(?!:)", arg)
                labels.append(lm.group(1) if lm else "_")
        calls.append((labels, has_try, raw_call))
    return calls


# ---------------------------------------------------------------------------
# Rule Implementations
# ---------------------------------------------------------------------------


def _check_answer_disclosure(
    entrypoint: str, solution: str, context: str, user_prompt: str | None
) -> list[GateFinding]:
    findings: list[GateFinding] = []
    ep_clean = strip_fences(entrypoint)
    sol_clean = strip_fences(solution)
    ep_norm = _normalize_ws(ep_clean)
    sol_norm = _normalize_ws(sol_clean)

    # 1. Full answer inclusion in entrypoint or user prompt (outside context)
    if sol_norm and len(sol_norm) >= 20:
        if sol_norm in ep_norm:
            findings.append(
                GateFinding(
                    rule="answer_disclosure",
                    severity="reject",
                    defect_class="answer_disclosure",
                    detail="Requested declaration (ENTRYPOINT) contains the complete teacher solution.",
                )
            )
            return findings
        if user_prompt:
            # Remove the legitimate context block before checking user prompt for full solution
            prompt_wo_ctx = user_prompt.replace(strip_fences(context), "") if context and context != "NONE" else user_prompt
            if sol_norm in _normalize_ws(prompt_wo_ctx):
                findings.append(
                    GateFinding(
                        rule="answer_disclosure",
                        severity="reject",
                        defect_class="answer_disclosure",
                        detail="User prompt (outside context) contains the complete teacher solution.",
                    )
                )
                return findings

    # 2. Entrypoint contains an implementation body `{ ... }` inside a func/init/subscript
    ep_masked = _strip_comments_and_strings(ep_clean)
    if "{" in ep_masked and "}" in ep_masked:
        brace_start = ep_masked.find("{")
        brace_end = _find_matching_delim(ep_masked, brace_start, "{", "}")
        inner_body = ep_masked[brace_start + 1 : brace_end] if brace_end != -1 else ep_masked[brace_start + 1 :]
        # Strip `{ get }` / `{ get set }` property getter/setter stubs before checking for executable bodies
        inner_no_accessors = re.sub(r"\{\s*get(?:\s+set)?\s*\}", "", inner_body)
        if re.search(r"\b(?:return|guard|precondition|throw|while|switch)\b|\bfor\s+[A-Za-z_(][^:\n]*\bin\b", inner_no_accessors) or re.search(
            r"\b(?:func|init|subscript)\b[^\n{]*\{", inner_no_accessors
        ):
            findings.append(
                GateFinding(
                    rule="answer_disclosure",
                    severity="reject",
                    defect_class="answer_disclosure",
                    detail="Requested declaration (ENTRYPOINT) includes an implementation body instead of a header.",
                )
            )
    return findings


def _check_vacuous_assertions(tests: str) -> list[GateFinding]:
    findings: list[GateFinding] = []
    masked = _strip_comments_and_strings(tests)

    if TRIVIAL_ASSERT_RE.search(masked):
        findings.append(
            GateFinding(
                rule="vacuous_assertion",
                severity="reject",
                defect_class="vacuous_test",
                detail="Test contains trivial `assert(true)`.",
            )
        )

    # Check every assert(...) expression for `|| true`, `true ||`, or tautological `X == X`
    for m in re.finditer(r"\bassert\s*\(", masked):
        open_idx = m.end() - 1
        close_idx = _find_matching_delim(masked, open_idx, "(", ")")
        if close_idx == -1:
            continue
        cond = masked[open_idx + 1 : close_idx]
        # Take only first argument before any message comma
        parts = _split_top_level_commas(cond)
        if not parts:
            continue
        expr = parts[0].strip()
        if re.search(r"\|\|\s*true\b|\btrue\s*\|\|", expr):
            findings.append(
                GateFinding(
                    rule="vacuous_assertion",
                    severity="reject",
                    defect_class="vacuous_test",
                    detail=f"Test contains vacuous `|| true` assertion: `{expr[:80]}`.",
                )
            )
        # Tautological pure-expression self-equality: `a == a` (excluding function calls with parens)
        eq_m = re.fullmatch(
            r"([A-Za-z_]\w*(?:\.[A-Za-z_]\w*|\[[^\]]+\])*)\s*==\s*([A-Za-z_]\w*(?:\.[A-Za-z_]\w*|\[[^\]]+\])*)",
            expr,
        )
        if eq_m and eq_m.group(1) == eq_m.group(2):
            findings.append(
                GateFinding(
                    rule="vacuous_assertion",
                    severity="reject",
                    defect_class="vacuous_test",
                    detail=f"Test contains tautological self-equality assertion: `{expr}`.",
                )
            )
    return findings


def _check_missing_failure_assertions(tests: str) -> list[GateFinding]:
    """Detect `do { try ... } catch { assert(error ...) }` blocks missing a failure path in `do`."""
    findings: list[GateFinding] = []
    masked = _strip_comments_and_strings(tests)
    fail_re = re.compile(r"\b(?:assert\s*\(\s*false\b|assertionFailure\s*\(|fatalError\s*\(|preconditionFailure\s*\()")

    for m in re.finditer(r"\bdo\s*\{", masked):
        do_open = m.end() - 1
        do_close = _find_matching_delim(masked, do_open, "{", "}")
        if do_close == -1:
            continue
        do_body = masked[do_open + 1 : do_close]
        # Only inspect do-blocks that actually contain a throwing `try ` (not `try?` / `try!`)
        if not re.search(r"\btry\s+", do_body):
            continue
        # Look for immediately following `catch` clause(s)
        pos = do_close + 1
        catch_bodies: list[str] = []
        catch_headers: list[str] = []
        while True:
            cm = re.match(r"\s*catch\b([^{]*)\{", masked[pos:])
            if not cm:
                break
            c_open = pos + cm.end() - 1
            c_close = _find_matching_delim(masked, c_open, "{", "}")
            if c_close == -1:
                break
            catch_headers.append(cm.group(1).strip())
            catch_bodies.append(masked[c_open + 1 : c_close])
            pos = c_close + 1
        if not catch_bodies:
            continue

        # Is this a happy-path do/catch (catch fails the test) vs error-expectation do/catch?
        all_catches_fail = all(bool(fail_re.search(cb)) for cb in catch_bodies)
        if all_catches_fail:
            continue

        # Error-expectation do/catch: check if `do` fails on non-throw OR sets/checks a threw flag
        if fail_re.search(do_body):
            continue

        # Check if catch assigns a boolean/error variable asserted immediately after the do/catch block
        assigned_vars = [
            fm.group(1)
            for cb in catch_bodies
            for fm in re.finditer(r"\b([A-Za-z_]\w*)\s*=\s*(?!=)", cb)
        ]
        if assigned_vars:
            after = masked[pos : pos + 350]
            if any(re.search(rf"\bassert\s*\([^)]*\b{re.escape(vn)}\b", after) for vn in assigned_vars):
                continue

        # Definite missing failure assertion when catch explicitly asserts on error
        catch_asserts_error = any(
            re.search(r"\bassert\s*\(", cb) or bool(ch)
            for ch, cb in zip(catch_headers, catch_bodies)
        )
        if catch_asserts_error:
            findings.append(
                GateFinding(
                    rule="missing_failure_assertion",
                    severity="reject",
                    defect_class="missing_failure_assertion",
                    detail="Error-checking `do { try ... } catch` lacks a failure assertion in `do` (silently passes if no error is thrown).",
                )
            )
            break  # One finding per task is sufficient
    return findings


def _check_suspicious_index_reuse(tests: str) -> list[GateFinding]:
    """Detect String literals subscripted by a `.range` or index produced from a different String."""
    findings: list[GateFinding] = []
    # Map variable name -> string literal passed when initializing it (e.g., `let r2 = ...("...")`)
    var_sources: dict[str, set[str]] = {}
    for m in re.finditer(r"\b(?:let|var)\s+([A-Za-z_]\w*)\s*=\s*([^\n]+)", tests):
        vname, rhs = m.group(1), m.group(2)
        lits = set(re.findall(r'"([^"\\]*(?:\\.[^"\\]*)*)"', rhs))
        if lits:
            var_sources[vname] = lits

    # Look for `"literal"[expr]` using balanced bracket matching (handles e.g. `r2[0].range`)
    for m in re.finditer(r'"([^"\\]*(?:\\.[^"\\]*)*)"\s*\[', tests):
        lit = m.group(1)
        open_idx = m.end() - 1
        close_idx = _find_matching_delim(tests, open_idx, "[", "]")
        if close_idx == -1:
            continue
        sub_expr = tests[open_idx + 1 : close_idx].strip()
        vm = re.match(r"([A-Za-z_]\w*)(.*)", sub_expr)
        if not vm:
            continue
        var_name, tail = vm.group(1), vm.group(2)
        if not re.search(r"\.range\b|index|Index|start|end", tail):
            continue
        if var_name in var_sources:
            if lit not in var_sources[var_name]:
                findings.append(
                    GateFinding(
                        rule="suspicious_index_reuse",
                        severity="reject",
                        defect_class="suspicious_index_reuse",
                        detail=f"String literal `{lit[:30]}` subscripted by `{sub_expr}`, which was produced from a different string.",
                    )
                )
        else:
            findings.append(
                GateFinding(
                    rule="suspicious_index_reuse",
                    severity="review",
                    defect_class="suspicious_index_reuse",
                    detail=f"String literal `{lit[:30]}` subscripted by `{sub_expr}` with unverified source string.",
                )
            )
    return findings


def _check_undeclared_interfaces(
    track: str,
    task: str,
    context: str,
    entrypoint: str,
    solution: str,
    tests: str,
) -> list[GateFinding]:
    """Detect tests calling undeclared initializers, defaults, or methods on the target type."""
    if track != "context_unit":
        return []
    findings: list[GateFinding] = []
    kind, target_name, conformed_protos = _extract_target_type(entrypoint)
    if not target_name:
        return []

    ctx_decls = _extract_protocol_and_type_bodies(context)
    # Collect all declared initializers from conformed protocols, target type in context (if extension), and task prose
    declared_inits: list[tuple[list[tuple[str, bool]], bool, bool]] = []
    declared_methods: set[str] = set()
    declared_props: set[str] = set()

    # Include protocols listed in entrypoint AND any protocol mentioned as conformed in context
    proto_bodies: list[str] = []
    for p in conformed_protos:
        if p in ctx_decls:
            proto_bodies.append(ctx_decls[p][1])
    if target_name in ctx_decls:
        t_kind, t_body = ctx_decls[target_name]
        proto_bodies.append(t_body)
        if t_kind == "struct":
            mw = _extract_struct_memberwise_init(t_body)
            if mw is not None:
                declared_inits.append((mw, False, False))

    # Also include signature-only stubs declared inside ENTRYPOINT itself (e.g., `struct Foo { init(...) }`)
    ep_clean = strip_fences(entrypoint)
    if "{" in ep_clean:
        ep_brace = ep_clean.find("{")
        ep_end = _find_matching_delim(ep_clean, ep_brace, "{", "}")
        ep_body = ep_clean[ep_brace + 1 : ep_end] if ep_end != -1 else ep_clean[ep_brace + 1 :]
        proto_bodies.append(ep_body)

    for body in proto_bodies:
        declared_inits.extend(_extract_declared_inits_from_body(body))
        for mm in re.finditer(r"\bfunc\s+([A-Za-z_]\w*)\s*(?:<[^>]+>)?\s*\(", body):
            declared_methods.add(mm.group(1))
        for pm in re.finditer(r"\b(?:var|let)\s+([A-Za-z_]\w*)\s*:", body):
            declared_props.add(pm.group(1))

    # Also collect explicitly declared inits from task prose
    task_inits = _extract_declared_inits_from_task(task, target_name)
    declared_inits.extend(task_inits)

    # Check all TargetName(...) calls in tests
    test_calls = _extract_test_calls_for_type(tests, target_name)
    reported_init_sigs: set[tuple[str, ...]] = set()
    for call_labels, has_try, raw_call in test_calls:
        sig_key = tuple(call_labels)
        if sig_key in reported_init_sigs:
            continue

        # Zero-arg `Target()`
        if not call_labels:
            if not declared_inits:
                # Zero-arg init with no declared init is standard for stateless structs/services,
                # UNLESS task prose explicitly says the initializer throws!
                if re.search(r"\binitializer\s+throws\b|\binit\s+throws\b", task, re.I) and not has_try:
                    findings.append(
                        GateFinding(
                            rule="contract_signature_mismatch",
                            severity="reject",
                            defect_class="contract_contradiction",
                            detail=f"Prompt states initializer throws, but tests call `{raw_call}` without `try`.",
                        )
                    )
                    reported_init_sigs.add(sig_key)
                continue
            # If declared_inits exist, check if any matches zero args (all defaulted or empty init)
            if any(_call_matches_init([], params) for params, _, _ in declared_inits):
                continue
            # Declared init requires arguments, yet test calls Target() with no args -> undeclared default!
            findings.append(
                GateFinding(
                    rule="undeclared_interface",
                    severity="reject",
                    defect_class="undeclared_default_argument",
                    detail=f"Tests call `{raw_call}`, but declared initializers require arguments without defaults.",
                )
            )
            reported_init_sigs.add(sig_key)
            continue

        # Non-empty call `Target(args...)`
        if any(_call_matches_init(call_labels, params) for params, _, _ in declared_inits):
            # Check throwing init mismatch if called with `try` while no throwing init is declared
            continue

        reported_init_sigs.add(sig_key)

        # Case A: Declared init exists with matching prefix/subset of labels, meaning test assumed undeclared default
        if declared_inits:
            is_omitted_arg = any(
                len(call_labels) < len(params)
                and all(lbl in [p[0] for p in params] for lbl in call_labels)
                for params, _, _ in declared_inits
            )
            if is_omitted_arg:
                findings.append(
                    GateFinding(
                        rule="undeclared_interface",
                        severity="reject",
                        defect_class="undeclared_default_argument",
                        detail=f"Tests call `{raw_call[:80]}` omitting parameter(s) that have no default value in declared `init`.",
                    )
                )
                continue

        # Case B: Unlabeled arguments `_` when no unlabeled init is declared anywhere
        if "_" in call_labels:
            findings.append(
                GateFinding(
                    rule="undeclared_interface",
                    severity="reject",
                    defect_class="undeclared_initializer",
                    detail=f"Tests call unlabeled initializer `{raw_call[:80]}`, which is not declared in context or task.",
                )
            )
            continue

        # Case C: Labeled arguments `Target(a: ..., b: ...)` not matching any declared init.
        # Distinguish definite reject (no init mentioned or protocol only has getters) vs review (prose mentions bound/default).
        task_mentions_all_labels = all(
            re.search(rf"\b{re.escape(lbl)}\b", task) for lbl in call_labels
        )
        task_mentions_init_or_default = bool(
            re.search(r"\b(?:init|initializ|construct|default|clamp|bound|capacity|limit)\b", task, re.I)
        )
        # If multiple labels or protocol only supplies getters and task does NOT mention all labels with construction/default wording:
        if len(call_labels) == 1 and task_mentions_all_labels and task_mentions_init_or_default and call_labels[0] not in declared_props:
            findings.append(
                GateFinding(
                    rule="undeclared_interface",
                    severity="review",
                    defect_class="ambiguous_initializer",
                    detail=f"Tests call `{raw_call[:80]}`; `{call_labels[0]}` is mentioned in prose without an explicit `init` signature.",
                )
            )
        else:
            findings.append(
                GateFinding(
                    rule="undeclared_interface",
                    severity="reject",
                    defect_class="undeclared_initializer",
                    detail=f"Tests require undeclared initializer `{target_name}({':'.join(call_labels)}:)` not specified in context or task.",
                )
            )

    # Check for failable init contradiction (prompt asks for failable init? / throwing failable, teacher omits ?)
    sol_clean = strip_fences(solution)
    if re.search(r"\bfailable\s+initializ|\binit\?\s*\(", task, re.I):
        if not re.search(r"\binit\?\s*\(", sol_clean):
            findings.append(
                GateFinding(
                    rule="contract_signature_mismatch",
                    severity="reject",
                    defect_class="contract_contradiction",
                    detail="Prompt requires a failable initializer (`init?`), but teacher solution omits failability.",
                )
            )

    # Check for protocol conformance stated in prose (e.g. "`Foo` conforms to `Bar`" or "conforming to `Bar`")
    for pm in re.finditer(
        rf"`?{re.escape(target_name)}`?\s+(?:must\s+|should\s+)?conform(?:s|ing)?\s+to\s+`?([A-Z][A-Za-z0-9_]*)`?",
        task,
    ):
        req_proto = pm.group(1)
        if req_proto in ctx_decls and ctx_decls[req_proto][0] == "protocol":
            # Verify solution header actually conforms to req_proto
            sol_header_m = re.search(
                rf"\b(?:struct|class|actor|enum|extension)\s+{re.escape(target_name)}\b[^{{]*",
                sol_clean,
            )
            if sol_header_m and not re.search(rf"\b{re.escape(req_proto)}\b", sol_header_m.group(0)):
                findings.append(
                    GateFinding(
                        rule="missing_conformance",
                        severity="reject",
                        defect_class="contract_contradiction",
                        detail=f"Prompt requires `{target_name}` to conform to `{req_proto}`, but solution omits conformance.",
                    )
                )

    # Check for undeclared methods called on target instances in tests
    if conformed_protos:
        # Track local variables initialized via `TargetName(...)`
        target_vars: set[str] = set()
        for vm in re.finditer(
            rf"\b(?:let|var)\s+([A-Za-z_]\w*)\s*=\s*(?:try[?!]?\s+)?{re.escape(target_name)}(?:<[^>]+>)?\s*\(",
            tests,
        ):
            target_vars.add(vm.group(1))
        for tv in target_vars:
            for cm in re.finditer(rf"\b{re.escape(tv)}\.([A-Za-z_]\w*)\s*\(", tests):
                meth = cm.group(1)
                if meth in declared_methods or meth in _SWIFT_STD_METHODS:
                    continue
                # Method must be explicitly declared in backticks or signature form in task, not merely an English word
                explicitly_signed = bool(
                    re.search(rf"`{re.escape(meth)}(?:\([^`]*\))?`|\b{re.escape(meth)}\s*\(", task)
                )
                if explicitly_signed:
                    continue
                findings.append(
                    GateFinding(
                        rule="undeclared_interface",
                        severity="reject",
                        defect_class="undeclared_method",
                        detail=f"Tests call undeclared method `.{meth}(...)` on `{target_name}` (absent from protocol and explicit task signatures).",
                    )
                )
                break

    # Check for backticked method signatures required in task prose that are completely absent from solution & tests
    for bm in re.finditer(r"`([a-z][A-Za-z0-9_]*)\((?:[^`()]*:)+[^`()]*\)`", task):
        req_meth = bm.group(1)
        if req_meth in ("init", "print", "assert"):
            continue
        if not re.search(rf"\bfunc\s+{re.escape(req_meth)}\b", sol_clean) and not re.search(
            rf"\.{re.escape(req_meth)}\s*\(", tests
        ):
            findings.append(
                GateFinding(
                    rule="missing_required_member",
                    severity="review",
                    defect_class="contract_contradiction",
                    detail=f"Task prose requires `{bm.group(0)}`, which is absent from solution and tests.",
                )
            )

    return findings


def _check_boundary_and_contract_risks(
    track: str,
    task: str,
    context: str,
    solution: str,
    tests: str,
) -> list[GateFinding]:
    """Static review-tier checks for arithmetic overflow, non-finite floats, and unstated errors."""
    findings: list[GateFinding] = []
    sol_masked = _strip_comments_and_strings(strip_fences(solution))
    task_low = task.lower()

    # Explicit overflow/saturation/domain guard phrases in task prose
    has_overflow_policy = bool(
        re.search(
            r"\b(?:overflow|saturat|clamp|wrap|wrapping|modulo|mod\s+10|int\.max|int\.min|no\s+overflow|fits?\s+in\s+`?int`?|within\s+`?int`?)\b",
            task_low,
        )
    )
    has_small_domain_bound = bool(
        re.search(
            r"\b(?:0\s*<=|1\s*<=|\b0\.\.\.<|\b1\.\.\.|at\s+most\s+\d{1,5}|between\s+\d+\s+and\s+\d+)\b",
            task_low,
        )
    )

    # 1. Wrapping arithmetic without wrapping/bitwise policy
    is_unsigned_bitwise = bool(re.search(r"\bUInt(?:32|64|16|8)?\b", sol_masked)) and bool(
        re.search(r"\b(?:bit|mask|submask|morton|shift|hash|crc|checksum|fnv)\b", task_low)
    )
    if (
        re.search(r"&[+\-*]", sol_masked)
        and not is_unsigned_bitwise
        and not re.search(r"\b(?:wrap|wrapping|modular|hash|crc|checksum|fnv)\b", task_low)
    ):
        findings.append(
            GateFinding(
                rule="wrapping_arithmetic_without_policy",
                severity="review",
                defect_class="numeric_overflow",
                detail="Solution uses wrapping operator (`&+`/`&-`/`&*`) without a wrapping/hash policy in the task.",
            )
        )

    # 2. Signed extrema / overflow-prone patterns without reportingOverflow or explicit policy
    uses_safe_overflow_api = bool(
        re.search(r"(?:adding|subtracting|multiplied)ReportingOverflow|\.magnitude\b|Int128|Double\(", sol_masked)
    )
    if not has_overflow_policy and not has_small_domain_bound and not uses_safe_overflow_api:
        risk_hits: list[str] = []
        if re.search(r"\babs\s*\(", sol_masked) and "Int.min" not in sol_masked:
            risk_hits.append("unchecked `abs(...)` on signed Int")
        if re.search(r"\bArray\s*\(\s*repeating\s*:[^)]*count\s*:\s*[A-Za-z_]\w*\s*\+\s*1\b", sol_masked):
            risk_hits.append("`count: n + 1` allocation trap on Int.max")
        if re.search(r"\bInt\s*\(\s*(?:[^)]*\bDouble\b|[^)]*\*[^)]*|[^)]*rounded\()", sol_masked) and "isFinite" not in sol_masked:
            risk_hits.append("unchecked float-to-Int conversion")
        if re.search(r"\.reduce\s*\(\s*0\s*,\s*\+\s*\)", sol_masked):
            risk_hits.append("unchecked `.reduce(0, +)` sum")
        if re.search(r"\b[A-Za-z_]\w*\s*\*\s*[A-Za-z_]\w*\s*/\s*[A-Za-z_]\w*", sol_masked):
            risk_hits.append("intermediate `a * b / c` multiplication before division")
        if risk_hits:
            findings.append(
                GateFinding(
                    rule="numeric_overflow_risk",
                    severity="review",
                    defect_class="numeric_overflow",
                    detail="; ".join(risk_hits[:3]),
                )
            )

    # 3. Non-finite Double/Float risk
    if re.search(r"\b(?:Double|Float)\b", sol_masked) and not re.search(r"\.(?:isFinite|isNaN|isInfinite)\b", sol_masked):
        if re.search(r"\b(?:guard|if)\s+[^;\n]*(?:<|<=|>|>=)\s*0", sol_masked) and not re.search(
            r"\bfinite\b|\bnan\b", task_low
        ):
            findings.append(
                GateFinding(
                    rule="nonfinite_float_risk",
                    severity="review",
                    defect_class="nonfinite_float",
                    detail="Floating-point validation uses ordering comparison without `.isFinite`/`.isNaN` guard.",
                )
            )

    # 4. Unstated error case in tests (context_unit)
    if track == "context_unit" and context and context != "NONE":
        ctx_decls = _extract_protocol_and_type_bodies(context)
        error_cases: set[str] = set()
        for name, (k, body) in ctx_decls.items():
            if k == "enum" and ("Error" in name or re.search(rf"\benum\s+{re.escape(name)}\s*:[^{{]*\bError\b", context)):
                for cm in re.finditer(r"\bcase\s+([A-Za-z_]\w*)", body):
                    error_cases.add(cm.group(1))
        for ec in sorted(error_cases):
            if re.search(rf"\.{re.escape(ec)}\b", tests):
                # Check if case name or its camelCase words appear in task prose
                words = [w.lower() for w in re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)", ec)]
                named_in_task = ec.lower() in task_low
                # Require either the exact case name OR all distinctive words (len >= 4) in task
                distinctive = [w for w in words if len(w) >= 4]
                words_in_task = bool(distinctive) and all(w in task_low for w in distinctive)
                if not named_in_task and not words_in_task:
                    findings.append(
                        GateFinding(
                            rule="unstated_error_case",
                            severity="review",
                            defect_class="unstated_error_case",
                            detail=f"Tests assert error case `.{ec}` which is not stated in the task prose.",
                        )
                    )
                    break

    return findings


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------


def check_parsed_task(
    *,
    track: str,
    task: str,
    context: str,
    entrypoint: str,
    solution: str,
    tests: str,
    user_prompt: str | None = None,
) -> QualityGateResult:
    """Run the reusable offline quality gate on a parsed task.

    Returns ``QualityGateResult`` with status:
      - ``"reject"`` if any definite-failure rule triggers (skip Docker & blind verify),
      - ``"review"`` if no reject triggers but one or more review-tier risks trigger,
      - ``"pass"`` otherwise.
    """
    findings: list[GateFinding] = []
    findings.extend(_check_answer_disclosure(entrypoint, solution, context, user_prompt))
    findings.extend(_check_vacuous_assertions(tests))
    findings.extend(_check_missing_failure_assertions(tests))
    findings.extend(_check_suspicious_index_reuse(tests))
    findings.extend(_check_undeclared_interfaces(track, task, context, entrypoint, solution, tests))
    findings.extend(_check_boundary_and_contract_risks(track, task, context, solution, tests))

    if any(f.severity == "reject" for f in findings):
        status = "reject"
    elif findings:
        status = "review"
    else:
        status = "pass"
    return QualityGateResult(status=status, findings=findings)


def check_sft_record(record: dict[str, Any]) -> QualityGateResult:
    """Convenience wrapper to run ``check_parsed_task`` on an existing Round 4 SFT record."""
    track = record["track"]
    user_prompt = record["user"]
    task, ctx_from_prompt, entry = extract_sections_from_user_prompt(user_prompt, track)
    ctx = record.get("context", ctx_from_prompt)
    return check_parsed_task(
        track=track,
        task=task,
        context=ctx,
        entrypoint=entry,
        solution=record["assistant"],
        tests=record["tests"],
        user_prompt=user_prompt,
    )
