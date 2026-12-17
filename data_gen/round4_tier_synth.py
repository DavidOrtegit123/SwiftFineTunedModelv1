"""Round 4 calibrated tier generator: three task forms, type targets and a cross-family contract gate.

Brief: docs/ROUND4_OPUS_CALIBRATED_TIER.md. Numbers and lint come from `round4_tier_spec`. This module extends the
synthesis v2 pipeline (`round4_context_synth_v2`, unchanged) without editing it. Per attempt, a failure at any step
excludes the task and nothing is repaired:

1. **Author call** (DeepSeek) → `TASK`, `CONTEXT` (context forms), `HEADER`, `SOLUTION`, `TESTS`, `WRONG` (required).
2. **Shape and lint**: form-specific header rules, then `lint_sections` (check count, reference length, assert or
   setup test lines, forbidden APIs, level tokens).
3. **Author checks** (Docker): reference passes 2× with a fresh marker; the trapping stub built from HEADER fails;
   WRONG fails.
4. **DeepSeek blind solve** from TASK + CONTEXT + HEADER, plus the two-way cross-tests.
5. **Cross-family solve**: an open-weight model outside the DeepSeek and Qwen families gets exactly the student's
   system and user prompt. Its code must pass the author tests. A failure is a quarantine (a possibly
   underspecified contract), counted and excluded.
6. **Screens**: builder schema and markers, `HeldOutDedup`, detector v2, SFT prefix, the near-duplicate index over v3,
   every Round 4 corpus and synthesis v2 run including Scale 2 and earlier tier batches, and an exact hash and
   declaration screen against Design A private-dev and sealed families from the frozen manifest (aggregate only).

Output is private: a new directory under `data/synth/round4/cal_tier_private/` (git-ignored), mode 0700, files 0600.

    uv run --offline python -m data_gen.round4_tier_synth --dry-run --batch pilot_1 \\
        --out-dir data/synth/round4/cal_tier_private/dry_pilot_1
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from data_gen import round4_context_synth_v2 as V2
from data_gen import round4_dataset_builder as builder
from data_gen.round4_tier_spec import (DIFFICULTY_LIMITS, FORM_SHARES, FORM_TRACK, FORMS, MIN_CHECKS, PILOT_SIZE,
                                       SPEC_LEVELS, TIER_VERSION, form_quotas, lint_sections, slot_difficulty)
from eval.benchmarks import SYSTEM_PROMPT, code_mentions_marker, extract_code, strip_thinking
from scripts.colab_round2_data import format_context_prompt

ROOT = builder.ROOT
OUT_ROOT = V2.OUT_ROOT
CAL_ROOT = OUT_ROOT / "cal_tier_private"
DESIGN_A_SPLIT = OUT_ROOT / "design_a_private" / "split.json"
SOURCE = "deepseek_cal_tier"
MODELS = V2.MODELS
FALLBACK_CROSS_MODEL = "deepseek-v4-pro"
AUTHOR_MAX_TOKENS = 2400
BLIND_MAX_TOKENS = 2000
CROSS_MAX_TOKENS = 1024  # DeepSeek-pro fallback second solver
CROSS_MAX_TOKENS_OPENROUTER = 1536  # OpenRouter solver only: room for low-effort reasoning plus code (Astra check)
CROSS_REASONING_EFFORTS = ("none", "low", "medium", "high")
MAX_CONSECUTIVE_EMPTY = 16
TRAP = 'fatalError("unimplemented")'
BATCH_RE = re.compile(r"^(?:pilot_[12]|full_[1-9]\d*)$")

# Frozen Design A student template (configs/round4_eval_config_design_a.json, round4_algo_user_template).
ALGO_USER_TEMPLATE = ("Write a Swift function for the following task.\n\nTask: {task}\n\nImplement this function:\n"
                      "```swift\n{entrypoint}\n```\n\nReturn only the complete Swift implementation in a single "
                      "```swift code block. Do not include tests, example usage, or a main function.")

# Ten-slot rotation: 4 algorithm, 3 context function and 3 context type slots per 10.
FORM_PATTERN: tuple[str, ...] = ("algorithm", "context_function", "context_type", "algorithm", "context_function",
                                 "context_type", "algorithm", "context_function", "context_type", "algorithm")
assert {f: FORM_PATTERN.count(f) for f in FORMS} == FORM_SHARES

FORM_TOPICS: dict[str, dict[str, str]] = {
    "algorithm": {
        "strings": "scanning a String character by character",
        "arrays": "a single pass over an array with running state",
        "counting": "counting or grouping values with a dictionary",
        "arithmetic": "integer arithmetic with division and remainders",
        "intervals": "closed integer ranges and their boundaries",
        "ordering": "sorting with an explicit tie-break rule",
    },
    "context_function": {
        "structs": "reading fields of supplied structs",
        "enums": "switching over a supplied enum",
        "errors": "throwing cases of a supplied error enum",
        "protocols": "calling requirements through a supplied protocol",
        "generics": "a generic function constrained by a supplied protocol",
        "optionals": "optional values inside supplied types",
    },
    "context_type": {
        "struct_conformance": "a struct with stored properties that conforms to a supplied protocol",
        "enum_conformance": "an enum whose cases conform to a supplied protocol",
        "class_state": "a final class whose mutable state changes through a supplied protocol",
        "extension_conformance": "an extension that makes a supplied struct conform to a supplied protocol",
        "mutating_requirements": "a struct implementing mutating requirements of a supplied protocol",
        "throwing_requirements": "a type implementing a throwing requirement with a supplied error enum",
    },
}

# Fresh everyday domains, disjoint from synthesis v2.
DOMAINS: tuple[str, ...] = (
    "library holds", "bike rentals", "orchard harvests", "choir rehearsals", "ferry tickets", "museum audio tours",
    "rooftop gardens", "chess clubs", "laundry machines", "recipe scaling", "aquarium tanks", "darts matches",
    "thrift store tags", "tram stops", "ice rink sessions", "community fridges", "map tiles", "bowling lanes",
    "pottery kilns", "beehive inspections", "radio playlists", "carpool rosters", "greenhouse sensors",
    "puzzle hunts", "food truck queues", "climbing routes", "quilt patterns", "train platforms",
    "dog walking routes", "school lockers", "weather stations", "theater seating",
)

FORM_INSTRUCTIONS: dict[str, str] = {
    "algorithm": ("The target is one top-level function over standard library types only (Int, Double, String, "
                  "Character, Bool, arrays, dictionaries, sets, optionals and tuples). It does not throw."),
    "context_function": ("CONTEXT supplies small supporting declarations (structs, enums, protocols or an error "
                         "enum). The target is one top-level function that uses at least one CONTEXT type."),
    "context_type": ("CONTEXT supplies one small protocol and any supporting types. The target is one type that "
                     "implements it: a struct, an enum or a final class that declares conformance to the CONTEXT "
                     "protocol, or an extension that makes a CONTEXT struct conform to it. Do not declare the "
                     "target type in CONTEXT."),
}
_HEADER_TEXT = {
    "function": "The single top-level target function signature, without a body.",
    "type": ("The target type skeleton: the declaration line with its conformances, then one member per line "
             "without bodies (stored properties with their types, initializer signatures, and method and computed "
             "property signatures such as `var total: Int { get }`), then the closing brace."),
}
_SOLUTION_TEXT = {
    "function": "The complete target function with the same signature and a body. Private helpers are allowed.",
    "type": ("The complete target type with exactly the members of HEADER, each with a body. Private helpers "
             "inside the type are allowed."),
}
_ERROR_RULE = {
    "algorithm": "Invalid input has one stated result (for example 0, an empty array or nil); the function does "
                 "not throw.",
    "context": ("Every error case and every associated value in CONTEXT has a sentence in TASK saying when it is "
                "produced and what each value means (for example which index)."),
}
_LEVEL_NOTE = {"core": "", "basic": " Keep it basic: no associated types and no `where` clauses.",
               "medium": " Medium difficulty: the task may combine two closely related steps."}

RULES = """Target: Swift 6.4 on Linux, compiled with `swiftc -swift-version 5 -Onone` as one main.swift file.
Foundation is available and already imported. Never write imports, and never use UIKit, SwiftUI, AppKit, Combine,
XCTest, networking, files, dates or clocks, randomness, sleeps, threads, dispatch queues, environment variables,
processes, printing or Task-based concurrency. Everything must be deterministic. Do not name any type `Task`.
TESTS are top-level statements: `assert(...)` checks plus simple setup lines (`let`/`var` bindings, method calls on
those values and `do { ... } catch { ... }` around throwing calls). No loops, no `if`, `guard` or `switch`, no helper
functions and no printing.
Reply with Markdown sections, each a line `### NAME` followed by its content. Code goes in one ```swift fence."""

AUTHOR_TEMPLATE = """Write ONE small, fresh Swift exercise about {domain} that practices {hint}.
{form_instruction}
It must be original: not a well-known textbook, LeetCode, HumanEval or Exercism problem.

Size: one core concept. The reference SOLUTION has at most {max_lines} non-blank lines.
TESTS contain {min_checks} to {max_checks} `assert(...)` checks on small, hand-checkable inputs.{level_note}

Contract rules (someone who sees only TASK{context_word} and HEADER must be able to pass every check):
1. TASK states every behavior a check relies on: empty and invalid input, error cases, ties, ordering, rounding and
   exact output format.
2. When several special cases can apply to one input, TASK says which one wins.
3. {error_rule}
4. The first check tests the main behavior on a typical input. Edge cases follow.
5. Trace each expected value by hand from TASK before writing its assertion.
6. At least one check fails for WRONG: confirm the correct and wrong results differ there.

Return exactly these sections:
### TASK
Plain-English contract. Do not show code or the solution.
{context_section}### HEADER
```swift
{header_text}
```
### SOLUTION
```swift
{solution_text}
```
### TESTS
```swift
The checks, as top-level statements.
```
### WRONG
```swift
A compiling variant of SOLUTION with one behavioral change that fails at least one check.
```"""

_CONTEXT_SECTION = """### CONTEXT
```swift
Supporting declarations only. Do NOT implement the target here.
```
"""

BLIND_TEMPLATE = """Independently implement the target below and independently write tests for it.

### TASK
{task}
{context_block}
### HEADER
```swift
{header}
```

Return exactly these sections:
### SOLUTION
```swift
The complete target with exactly this declaration and a body for every member. Private helpers are allowed.
```
### TESTS
```swift
Top-level assert(...) checks of the target, derived only from the TASK.
```"""

_BLIND_CONTEXT = """
### CONTEXT (already declared; do not repeat these declarations)
```swift
{context}
```
"""


class TypeHeaderError(ValueError):
    """A type-target header outside the supported one-member-per-line skeleton."""


# ---------------------------------------------------------------------------------------------- type targets

_TYPE_HEAD_RE = re.compile(r"^\s*(?:(?:public|internal|final)\s+)*(struct|class|enum|extension)\s+([A-Za-z_]\w*)"
                           r"\s*(?:<[^{}]*?>)?\s*(?::\s*([^{]*?))?\s*(?:\bwhere\b[^{]*)?\{\s*$")
_ATTRS = r"(?:@\w+(?:\([^)]*\))?\s+)*"
_MODS = (r"(?:(?:public|internal|fileprivate|private|final|static|class|mutating|nonmutating|override|required|"
         r"convenience|lazy|nonisolated|(?:public|internal|fileprivate|private)\(set\))\s+)*")
_PREFIX = _ATTRS + _MODS
_FUNC_RE = re.compile(rf"^{_PREFIX}func\s+[^\s(<]+")
_INIT_RE = re.compile(rf"^{_PREFIX}init[?!]?\s*[(<]")
_SUBSCRIPT_RE = re.compile(rf"^{_PREFIX}subscript\s*[(<]")
_COMPUTED_RE = re.compile(rf"^{_PREFIX}var\s+[A-Za-z_]\w*\s*:[^{{=]+\{{")
_STORED_RE = re.compile(rf"^{_PREFIX}(?:let|var)\s+[A-Za-z_]\w*\s*(?::[^{{=]+)?(?:=[^{{]+)?$")
_STATIC_RE = re.compile(rf"^{_ATTRS}(?:\w+\s+)*static\s")
_CASE_RE = re.compile(r"^(?:indirect\s+)?case\s+\S")
_TYPEALIAS_RE = re.compile(rf"^{_PREFIX}typealias\s+\w+\s*=")
_ACCESSOR_RE = re.compile(r"\{\s*get((?:\s+(?:async|throws(?:\([^)]*\))?))*)\s*(set)?\s*\}\s*$")
_DECL_NAME_RE = re.compile(r"\b(?:struct|class|enum|protocol|actor|typealias)\s+([A-Za-z_]\w*)")
_CONCRETE_RE = re.compile(r"\b(?:struct|class|enum)\s+([A-Za-z_]\w*)")
_PROTOCOL_RE = re.compile(r"\bprotocol\s+([A-Za-z_]\w*)")


def _nonblank(header: str) -> list[str]:
    return [ln for ln in header.strip("\n").splitlines() if ln.strip()]


def type_target(header: str) -> tuple[str, str, list[str]] | None:
    """(kind, name, conformances) for a `struct|class|enum|extension Name ... {` ... `}` skeleton, else None."""
    lines = _nonblank(header)
    if len(lines) < 2 or lines[-1].strip() != "}":
        return None
    m = _TYPE_HEAD_RE.match(lines[0])
    if not m:
        return None
    confs = [re.match(r"[A-Za-z_][\w.]*", c.strip()).group(0) for c in (m.group(3) or "").split(",")
             if re.match(r"\s*[A-Za-z_]", c)]
    return m.group(1), m.group(2), confs


def _stub_accessor(line: str, m: re.Match) -> str:
    head = line[:m.start()].rstrip()
    trap = "{ " + TRAP + " }"
    if m.group(2):
        return f"{head} {{ get {trap} set {trap} }}"
    effects = " ".join(m.group(1).split())
    return f"{head} {{ get {effects} {trap} }}" if effects else f"{head} {trap}"


def type_stub(header: str) -> str:
    """The header with a trapping body for every init, method, subscript and computed property; stored properties,
    enum cases, typealiases and comments unchanged. Raises TypeHeaderError for anything else."""
    target = type_target(header)
    if target is None:
        raise TypeHeaderError("not a single struct, class, enum or extension skeleton")
    kind = target[0]
    lines = header.strip("\n").splitlines()
    last = max(i for i, ln in enumerate(lines) if ln.strip())
    out = [lines[0]]
    for ln in lines[1:last]:
        s = ln.strip()
        if not s or s.startswith("//"):
            out.append(ln)
        elif _CASE_RE.match(s):
            if kind != "enum" or "{" in s:
                raise TypeHeaderError(f"enum case outside an enum: {s!r}")
            out.append(ln)
        elif _TYPEALIAS_RE.match(s) and "{" not in s:
            out.append(ln)
        elif _FUNC_RE.match(s) or _INIT_RE.match(s):
            if "{" in s or "}" in s:
                raise TypeHeaderError(f"member has a body: {s!r}")
            if s.count("(") != s.count(")") or s.endswith((",", "(")):
                raise TypeHeaderError(f"signature spans several lines: {s!r}")
            out.append(f"{ln.rstrip()} {{ {TRAP} }}")
        elif _SUBSCRIPT_RE.match(s) or _COMPUTED_RE.match(s):
            m = _ACCESSOR_RE.search(ln)
            if not m:
                raise TypeHeaderError(f"accessor must be {{ get }}, {{ get throws }} or {{ get set }}: {s!r}")
            out.append(_stub_accessor(ln, m))
        elif _STORED_RE.match(s):
            if kind == "extension" and not _STATIC_RE.match(s):
                raise TypeHeaderError(f"stored property in an extension: {s!r}")
            out.append(ln)
        else:
            raise TypeHeaderError(f"unsupported member line: {s!r}")
    out.append(lines[last])
    return "\n".join(out)


# ---------------------------------------------------------------------------------------------- validation

def _target(form: str, header: str) -> tuple[str, str] | None:
    if form == "context_type":
        t = type_target(header)
        return (t[0], t[1]) if t else None
    name = V2.func_name(header)
    return ("func", name) if name else None


def _declares_target(code: str, kind: str, name: str) -> bool:
    return bool(re.search(rf"\b{kind}\s+{re.escape(name)}\b", code or ""))


def validate_tier_author(sec: dict[str, str], form: str) -> str | None:
    """A rejection reason or None. Shape rules only; Swift validity is the compiler's job."""
    required = ("TASK", "CONTEXT", "HEADER", "SOLUTION", "TESTS", "WRONG") if form != "algorithm" else (
        "TASK", "HEADER", "SOLUTION", "TESTS", "WRONG")
    for k in required:
        if not (sec.get(k) or "").strip():
            return f"missing_{k.lower()}"
    reason = V2._validate_solution_tests(sec)
    if reason:
        return reason
    if any(code_mentions_marker(sec.get(k, "")) for k in V2.SECTIONS):
        return "marker_mention"
    header, context = sec["HEADER"], sec.get("CONTEXT", "")
    declared = set(_DECL_NAME_RE.findall(context))
    if form == "context_type":
        t = type_target(header)
        if t is None:
            return "bad_type_header"
        try:
            type_stub(header)
        except TypeHeaderError:
            return "bad_type_header"
        kind, name, confs = t
        if kind == "extension":
            if name not in set(_CONCRETE_RE.findall(context)):
                return "extension_target_not_in_context"
        else:
            if name in declared:
                return "context_defines_target"
            if not set(confs) & set(_PROTOCOL_RE.findall(context)):
                return "no_supplied_protocol"
    else:
        name = V2.func_name(header)
        if not name or "{" in header or len(V2.FUNC_NAME_RE.findall(header)) != 1:
            return "bad_header"
        if re.search(rf"\bfunc\s+{re.escape(name)}\b", context):
            return "context_defines_target"
        if form == "context_function" and not any(re.search(rf"\b{re.escape(d)}\b", header) for d in declared):
            return "header_ignores_context"
        kind = "func"
    if not _declares_target(sec["SOLUTION"], kind, name):
        return "solution_missing_target"
    if not _declares_target(sec["WRONG"], kind, name):
        return "wrong_missing_target"
    return None


def validate_tier_blind(sec: dict[str, str], form: str, header: str) -> str | None:
    reason = V2._validate_solution_tests(sec)
    if reason:
        return reason
    t = _target(form, header)
    if t is None or not _declares_target(sec["SOLUTION"], *t):
        return "blind_missing_target"
    return None


def stub_for(form: str, header: str) -> str:
    return type_stub(header) if form == "context_type" else V2.stub_for(header)


# ---------------------------------------------------------------------------------------------- prompts

def render_user(form: str, task: str, context: str, header: str) -> str:
    """The student prompt, exactly as Design A renders it for this track."""
    if form == "algorithm":
        return ALGO_USER_TEMPLATE.format(task=task.strip(), entrypoint=header.strip())
    return format_context_prompt(task, context, header)


def slot(i: int, spec_level: str = "core") -> dict:
    """Deterministic form × topic × domain rotation; slot i always gets the same spec."""
    form = FORM_PATTERN[i % len(FORM_PATTERN)]
    form_index = (i // len(FORM_PATTERN)) * FORM_SHARES[form] + FORM_PATTERN[:i % len(FORM_PATTERN)].count(form)
    topics = tuple(FORM_TOPICS[form])
    return {"index": i, "form": form, "form_index": form_index, "topic": topics[form_index % len(topics)],
            "domain": DOMAINS[(7 * i + i // len(DOMAINS)) % len(DOMAINS)], "spec_level": spec_level,
            "difficulty": slot_difficulty(spec_level, form_index)}


def author_messages(spec: dict) -> list[dict[str, str]]:
    form, lim = spec["form"], DIFFICULTY_LIMITS[spec["difficulty"]]
    shape = "type" if form == "context_type" else "function"
    prompt = AUTHOR_TEMPLATE.format(
        domain=spec["domain"], hint=FORM_TOPICS[form][spec["topic"]], form_instruction=FORM_INSTRUCTIONS[form],
        max_lines=lim.max_solution_lines, min_checks=MIN_CHECKS, max_checks=lim.max_checks,
        level_note=_LEVEL_NOTE[spec["difficulty"]], context_word="" if form == "algorithm" else ", CONTEXT",
        error_rule=_ERROR_RULE["algorithm" if form == "algorithm" else "context"],
        context_section="" if form == "algorithm" else _CONTEXT_SECTION,
        header_text=_HEADER_TEXT[shape], solution_text=_SOLUTION_TEXT[shape])
    return [{"role": "system", "content": RULES}, {"role": "user", "content": prompt}]


def blind_messages(form: str, task: str, context: str, header: str) -> list[dict[str, str]]:
    """The DeepSeek blind solver sees only the contract: never SOLUTION, TESTS or WRONG."""
    block = "" if form == "algorithm" else _BLIND_CONTEXT.format(context=context.strip())
    prompt = BLIND_TEMPLATE.format(task=task.strip(), context_block=block, header=header.strip())
    return [{"role": "system", "content": RULES}, {"role": "user", "content": prompt}]


def cross_messages(user: str) -> list[dict[str, str]]:
    """The cross-family solver gets exactly the student's prompt."""
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


# ---------------------------------------------------------------------------------------------- one attempt

@dataclass
class TierAttempt:
    spec: dict
    status: str = "pending"
    calls: list[dict] = field(default_factory=list)
    checks: dict = field(default_factory=dict)
    sections: dict = field(default_factory=dict)
    blind: dict = field(default_factory=dict)
    cross: dict = field(default_factory=dict)
    issues: list[str] = field(default_factory=list)
    stop: bool = False

    def record(self) -> dict:
        return {"index": self.spec["index"], "form": self.spec["form"], "topic": self.spec["topic"],
                "domain": self.spec["domain"], "difficulty": self.spec["difficulty"], "status": self.status,
                "checks": self.checks, "calls": self.calls, "issues": self.issues[:20], "sections": self.sections,
                "blind": self.blind, "cross": self.cross}


def cross_max_tokens(cross_family: bool) -> int:
    """Second-solver output limit: 1,536 for the OpenRouter solver, 1,024 for the DeepSeek-pro fallback."""
    return CROSS_MAX_TOKENS_OPENROUTER if cross_family else CROSS_MAX_TOKENS


def cross_reasoning(effort: str) -> dict | None:
    """The pinned OpenRouter reasoning setting: reasoning kept out of the reply, or none sent."""
    if effort not in CROSS_REASONING_EFFORTS:
        raise ValueError(f"reasoning effort must be one of {CROSS_REASONING_EFFORTS}")
    return None if effort == "none" else {"effort": effort, "exclude": True}


def run_attempt(spec: dict, rid: str, *, chat: V2.ChatFn, cross_chat: V2.ChatFn, executor: V2.Executor, model: str,
                cross_model: str, cross_max_tokens: int = CROSS_MAX_TOKENS) -> TierAttempt:
    """Generate and gate one task. Never screens or writes. API errors stop the run, keeping earlier calls."""
    att = TierAttempt(spec)
    try:
        _attempt(att, rid, chat=chat, cross_chat=cross_chat, executor=executor, model=model, cross_model=cross_model,
                 cross_max_tokens=cross_max_tokens)
    except Exception as e:  # noqa: BLE001 - classified and recorded
        att.status, att.stop = V2.classify_error(e)
        att.issues = [str(e)[:300]]
    return att


def _attempt(att: TierAttempt, rid: str, *, chat, cross_chat, executor, model: str, cross_model: str,
             cross_max_tokens: int = CROSS_MAX_TOKENS) -> None:
    form = att.spec["form"]
    reply = V2._call(chat, att, "author", author_messages(att.spec), AUTHOR_MAX_TOKENS, 0.8, model, rid)
    sec = V2.split_sections(reply)
    att.sections = sec
    reason = validate_tier_author(sec, form)
    if reason:
        att.status = f"reject_{reason}"
        return
    att.issues = lint_sections(sec, form, att.spec["difficulty"])
    if att.issues:
        att.status = "reject_lint"
        return
    ctx, sol, tests, header = sec.get("CONTEXT", ""), sec["SOLUTION"], sec["TESTS"], sec["HEADER"]
    for name, code, runs, want in (("author", sol, 2, "pass"), ("stub", stub_for(form, header), 1, "fail"),
                                   ("wrong", sec["WRONG"], 1, "fail")):
        att.checks[name] = V2.verify(executor, ctx, code, tests, runs=runs)
        if att.checks[name] != want:
            outcome = att.checks[name]
            att.status = "reject_wrong_passes" if (name, outcome) == ("wrong", "pass") else f"reject_{name}_{outcome}"
            return

    breply = V2._call(chat, att, "blind", blind_messages(form, sec["TASK"], ctx, header), BLIND_MAX_TOKENS, 0.2,
                      model, rid)
    bsec = V2.split_sections(breply)
    att.blind = {k: bsec.get(k, "") for k in ("SOLUTION", "TESTS")}
    reason = validate_tier_blind(bsec, form, header)
    if reason:
        att.status = f"reject_{reason}"
        return
    for name, (s, t, runs) in {"blind_own": (bsec["SOLUTION"], bsec["TESTS"], 2),
                               "author_on_blind_tests": (sol, bsec["TESTS"], 1),
                               "blind_on_author_tests": (bsec["SOLUTION"], tests, 1)}.items():
        att.checks[name] = V2.verify(executor, ctx, s, t, runs=runs)
        if att.checks[name] != "pass":
            att.status = f"reject_{name}_{att.checks[name]}"
            return

    user = render_user(form, sec["TASK"], ctx, header)
    creply = V2._call(cross_chat, att, "cross", cross_messages(user), cross_max_tokens, 0.2, cross_model, rid)
    answer, think_err = strip_thinking(creply, "off")
    code = "" if think_err else extract_code(answer)
    att.cross = {"model": cross_model, "code": code}
    if not code.strip():
        att.status = "quarantine_cross_family_empty"
    elif code_mentions_marker(code):
        att.status = "quarantine_cross_family_marker"
    else:
        att.checks["cross_family"] = V2.verify(executor, ctx, code, tests, runs=1)
        ok = att.checks["cross_family"] == "pass"
        att.status = "verified" if ok else f"quarantine_cross_family_{att.checks['cross_family']}"


# ---------------------------------------------------------------------------------------------- rows and screens

def make_tier_rows(rid: str, spec: dict, sec: dict[str, str], *, model: str, cross_model: str, cross_family: bool,
                   batch: str) -> tuple[dict, dict]:
    form = spec["form"]
    context = "" if form == "algorithm" else sec["CONTEXT"]
    base = {
        "id": rid, "family_id": f"fam_{rid}", "source": SOURCE, "generator_version": TIER_VERSION, "model": model,
        "cross_model": cross_model, "cross_family": cross_family, "batch": batch, "form": form,
        "topic": spec["topic"], "domain": spec["domain"], "difficulty": spec["difficulty"],
        "spec_level": spec["spec_level"], "track": FORM_TRACK[form], "category": form,
        "system": SYSTEM_PROMPT, "user": render_user(form, sec["TASK"], context, sec["HEADER"]),
        "context": context, "entrypoint": sec["HEADER"],
        "train_only": False, "holdout_eligible": True, "independently_verified": True, "repaired": False,
    }
    sft = dict(base, assistant=f"```swift\n{sec['SOLUTION']}\n```")
    rl = dict(base, kind="unit_assert", tests=sec["TESTS"], pass_marker="per_job_secret_v2")
    return sft, rl


def tier_corpus_runs(root: Path = OUT_ROOT) -> list[Path]:
    """Every synthesis v2 run and every earlier tier batch with retained rows (dry runs excluded)."""
    runs: list[Path] = []
    for p in sorted(root.glob("synth_v2_*")) + sorted((root / CAL_ROOT.name).glob("*")):
        if not p.is_dir():
            continue
        s = p / "summary.json"
        if not s.is_file():
            if (p / "sft.jsonl").exists() or (p / "rl.jsonl").exists():
                raise RuntimeError(f"{p.name}: retained rows without summary.json")
            continue
        summary = json.loads(s.read_text(encoding="utf-8"))
        if summary.get("dry_run") or (p.parent.name == CAL_ROOT.name and summary.get("version") != TIER_VERSION):
            continue
        runs.append(p)
    return runs


_FP_HASHES = ("prompt_stripped_hash", "code_norm_hash", "context_norm_hash", "tests_norm_hash", "entrypoint_norm_hash")
_MANIFEST_HASHES = ("prompt_hashes", "code_hashes", "context_hashes", "tests_hashes", "entrypoint_hashes")


class HoldoutHashScreen:
    """Exact content hashes and declaration signatures of Design A private-dev and sealed families, read from the
    frozen manifest only. Violations name no family; only aggregate counts are kept."""

    SPLITS = ("private_dev", "sealed_test")

    def __init__(self, manifest: dict):
        self.hashes: set[str] = set()
        self.decls: set[str] = set()
        self.counts = {s: 0 for s in self.SPLITS}
        for meta in (manifest.get("families") or {}).values():
            if meta.get("split") not in self.SPLITS:
                continue
            self.counts[meta["split"]] += 1
            for k in _MANIFEST_HASHES:
                self.hashes.update(meta.get(k) or [])
            self.decls.update(meta.get("decl_signatures") or [])
        self.hits = 0

    def __call__(self, sft: dict, rl: dict) -> list[str]:
        from data_gen.dedup import fingerprint_record
        for row in (sft, rl):
            fp = fingerprint_record(row, label=str(row.get("id")))
            if any(getattr(fp, k) and getattr(fp, k) in self.hashes for k in _FP_HASHES) or (
                    set(fp.decl_signatures) & self.decls):
                self.hits += 1
                return [f"{sft['id']}: matches a Design A holdout family (exact hash or declaration)"]
        return []


class TierScreens(V2.BuilderScreens):
    """Synthesis v2 screens plus Scale 2 and earlier tier batches in the index, and the Design A holdout screen."""

    def __init__(self, manifest_path: Path = DESIGN_A_SPLIT, config_path: Path = builder.DESIGN_A_CONFIG):
        super().__init__()
        self.extra_runs = [p for p in tier_corpus_runs() if p not in V2.PRIOR_RUNS]
        for run_dir in self.extra_runs:
            ids = json.loads((run_dir / "summary.json").read_text(encoding="utf-8")).get("retained_ids") or []
            for kind in ("sft", "rl"):
                rows = builder.read_jsonl(run_dir / f"{kind}.jsonl")
                if [r["id"] for r in rows] != ids:
                    raise RuntimeError(f"{run_dir.name} {kind} rows do not match retained IDs")
                for row in rows:
                    self.corpus.add_record(row, label=f"{run_dir.name}:{kind}:{row['id']}")
        self.holdout = HoldoutHashScreen(builder.load_design_a_manifest(manifest_path, config_path))

    def __call__(self, sft: dict, rl: dict) -> list[str]:
        return super().__call__(sft, rl) or self.holdout(sft, rl)

    def accept(self, sft: dict, rl: dict) -> None:
        for row in (sft, rl):
            self.corpus.add_record(row, label=f"cal_tier:{row['id']}")

    def report(self) -> dict:
        return {"extra_runs": [p.name for p in self.extra_runs], "holdout_families": dict(self.holdout.counts),
                "holdout_hits": self.holdout.hits}


# ---------------------------------------------------------------------------------------------- run loop

@dataclass
class TierRunConfig:
    out_dir: Path
    targets: dict[str, int]
    max_attempts: int
    spec_level: str = "core"
    batch: str = "pilot_1"
    model: str = "deepseek-flash"
    cross_model: str = ""
    cross_family: bool = True
    workers: int = 4
    tag: str = ""
    start_index: int = 0
    cross_max_tokens: int = CROSS_MAX_TOKENS


def _open_private(path: Path):
    return os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8")


def _tighten_private_files(path: Path) -> None:
    """Set every file directly in a run directory to 0600 (the DeepSeek client writes its ledgers 0644)."""
    for p in Path(path).iterdir():
        if p.is_file():
            os.chmod(p, 0o600)


def _make_private_dir(path: Path) -> None:
    """Create `path` (and the private tier root when `path` is inside it) with mode 0700."""
    path = Path(path)
    if CAL_ROOT.resolve() in path.resolve().parents:
        CAL_ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(CAL_ROOT, 0o700)
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(path, 0o700)


def run(cfg: TierRunConfig, *, chat: V2.ChatFn, cross_chat: V2.ChatFn, executor: V2.Executor, screen: V2.Screen,
        accept: Callable[[dict, dict], None] = lambda s, r: None,
        can_afford: Callable[[list[dict], int], bool] = lambda m, pending: True) -> dict:
    """Attempt waves of slots in order, skipping forms already at target, until every form meets its target."""
    if set(cfg.targets) != set(FORMS) or any(int(v) < 0 for v in cfg.targets.values()):
        raise ValueError(f"targets must give a nonnegative count for each of {FORMS}")
    _make_private_dir(cfg.out_dir)
    paths = {k: cfg.out_dir / f"{k}.jsonl" for k in ("sft", "rl", "attempts")}
    for p in paths.values():
        if p.exists():
            raise FileExistsError(p)
    files = {k: _open_private(p) for k, p in paths.items()}
    tag = cfg.tag or dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d%H%M")
    statuses: Counter = Counter()
    retained: list[str] = []
    kept = {f: 0 for f in FORMS}
    consecutive_empty = attempts = 0
    i = cfg.start_index
    stop_reason = ""
    failures: list[str] = []

    def guard(fn):
        def wrapped(**kwargs):
            if failures:
                raise RuntimeError("dispatch stopped after API error")
            try:
                return fn(**kwargs)
            except Exception as exc:
                failures.append(V2.classify_error(exc)[0])
                raise
        return wrapped

    g_chat, g_cross = guard(chat), guard(cross_chat)
    try:
        with ThreadPoolExecutor(max_workers=max(1, cfg.workers)) as pool:
            while True:
                if all(kept[f] >= cfg.targets[f] for f in FORMS):
                    stop_reason = "targets_met"
                    break
                if attempts >= cfg.max_attempts:
                    stop_reason = "max_attempts"
                    break
                width = min(max(1, cfg.workers), MAX_CONSECUTIVE_EMPTY - consecutive_empty,
                            cfg.max_attempts - attempts)
                wave, inflight = [], Counter()
                while len(wave) < width and not all(kept[f] + inflight[f] >= cfg.targets[f] for f in FORMS):
                    spec = slot(i, cfg.spec_level)
                    if kept[spec["form"]] + inflight[spec["form"]] >= cfg.targets[spec["form"]]:
                        i += 1
                        continue
                    if not can_afford(author_messages(spec), len(wave)):
                        stop_reason = "budget"
                        break
                    rid = f"r4cal_{cfg.batch}_{tag}_{spec['index']:03d}"
                    wave.append((spec, rid, pool.submit(run_attempt, spec, rid, chat=g_chat, cross_chat=g_cross,
                                                        executor=executor, model=cfg.model,
                                                        cross_model=cfg.cross_model,
                                                        cross_max_tokens=cfg.cross_max_tokens)))
                    inflight[spec["form"]] += 1
                    i += 1
                attempts += len(wave)
                halt = stop_reason == "budget"
                for spec, rid, fut in wave:  # results in slot order
                    att = fut.result()
                    if att.stop:
                        halt = True
                        stop_reason = failures[0] if failures else att.status
                    if att.status == "verified":
                        sft, rl = make_tier_rows(rid, spec, att.sections, model=cfg.model,
                                                 cross_model=cfg.cross_model, cross_family=cfg.cross_family,
                                                 batch=cfg.batch)
                        att.issues = screen(sft, rl)
                        if att.issues:
                            att.status = "reject_screen"
                        else:
                            att.status = "retained"
                            accept(sft, rl)
                            retained.append(rid)
                            kept[spec["form"]] += 1
                            for kind, row in (("sft", sft), ("rl", rl)):
                                files[kind].write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                    statuses[att.status] += 1
                    consecutive_empty = 0 if att.status == "retained" else consecutive_empty + 1
                    files["attempts"].write(json.dumps(dict(att.record(), id=rid), ensure_ascii=False) + "\n")
                    for f in files.values():
                        f.flush()
                if halt or not wave:
                    stop_reason = stop_reason or "no_slots"
                    break
                if consecutive_empty >= MAX_CONSECUTIVE_EMPTY:
                    stop_reason = "no_yield"
                    break
    finally:
        for f in files.values():
            f.close()
    n = sum(statuses.values())
    return {"version": TIER_VERSION, "batch": cfg.batch, "spec_level": cfg.spec_level, "model": cfg.model,
            "cross_model": cfg.cross_model, "cross_family": cfg.cross_family, "tag": tag, "targets": cfg.targets,
            "attempts": n, "retained": len(retained), "retained_by_form": kept,
            "quarantined": sum(c for s, c in statuses.items() if s.startswith("quarantine_")),
            "retention": round(len(retained) / n, 4) if n else 0.0, "statuses": dict(sorted(statuses.items())),
            "stop_reason": stop_reason, "retained_ids": retained, "start_index": cfg.start_index,
            "cross_max_tokens": cfg.cross_max_tokens}


# ---------------------------------------------------------------------------------------------- CLI

PLACEHOLDERS: dict[str, dict[str, str]] = {
    "algorithm": {"TASK": "placeholder task", "HEADER": "func placeholder(_ xs: [Int]) -> Int",
                  "SOLUTION": "func placeholder(_ xs: [Int]) -> Int {\n    xs.count\n}",
                  "TESTS": "assert(placeholder([1]) == 1)\nassert(placeholder([]) == 0)\nassert(placeholder([1, 2]) == 2)",
                  "WRONG": "func placeholder(_ xs: [Int]) -> Int {\n    0\n}"},
    "context_function": {"TASK": "placeholder task", "CONTEXT": "struct P {\n    let n: Int\n}",
                         "HEADER": "func placeholder(_ p: P) -> Int",
                         "SOLUTION": "func placeholder(_ p: P) -> Int {\n    p.n\n}",
                         "TESTS": "assert(placeholder(P(n: 1)) == 1)\nassert(placeholder(P(n: 0)) == 0)\n"
                                  "assert(placeholder(P(n: 2)) == 2)",
                         "WRONG": "func placeholder(_ p: P) -> Int {\n    0\n}"},
    "context_type": {"TASK": "placeholder task", "CONTEXT": "protocol Q {\n    func doubled() -> Int\n}",
                     "HEADER": "struct R: Q {\n    let n: Int\n    func doubled() -> Int\n}",
                     "SOLUTION": "struct R: Q {\n    let n: Int\n    func doubled() -> Int { n * 2 }\n}",
                     "TESTS": "assert(R(n: 1).doubled() == 2)\nassert(R(n: 0).doubled() == 0)\n"
                              "assert(R(n: 3).doubled() == 6)",
                     "WRONG": "struct R: Q {\n    let n: Int\n    func doubled() -> Int { n }\n}"},
}


def dry_run(cfg: TierRunConfig) -> dict:
    """$0: render author prompts for the first max_attempts slots and one blind and cross prompt per form; check
    placeholder rows, lint and stubs. No key, no API, no Docker."""
    _make_private_dir(cfg.out_dir)
    specs = [slot(i, cfg.spec_level) for i in range(cfg.start_index, cfg.start_index + cfg.max_attempts)]
    schema: list[str] = []
    lint: dict[str, list[str]] = {}
    with _open_private(cfg.out_dir / "dry_run_prompts.jsonl") as f:
        for spec in specs:
            f.write(json.dumps({"kind": "author", "form": spec["form"], "spec": spec,
                                "messages": author_messages(spec)}, ensure_ascii=False) + "\n")
        for form in FORMS:
            ph = PLACEHOLDERS[form]
            ctx = ph.get("CONTEXT", "")
            f.write(json.dumps({"kind": "blind", "form": form,
                                "messages": blind_messages(form, ph["TASK"], ctx, ph["HEADER"])}) + "\n")
            f.write(json.dumps({"kind": "cross", "form": form,
                                "messages": cross_messages(render_user(form, ph["TASK"], ctx, ph["HEADER"]))}) + "\n")
            spec = next(s for s in (slot(i, cfg.spec_level) for i in range(10)) if s["form"] == form)
            reason = validate_tier_author(ph, form)
            stub_for(form, ph["HEADER"])
            sft, rl = make_tier_rows(f"r4cal_{cfg.batch}_dryrun_{spec['index']:03d}", spec, ph, model=cfg.model,
                                     cross_model=cfg.cross_model or "dry-run", cross_family=cfg.cross_family,
                                     batch=cfg.batch)
            schema += builder.check_schema([sft], [rl]) + builder.rl_marker_violations([rl])
            lint[form] = ([f"validate:{reason}"] if reason else []) + lint_sections(ph, form, spec["difficulty"])
    return {"version": TIER_VERSION, "dry_run": True, "batch": cfg.batch, "spec_level": cfg.spec_level,
            "targets": cfg.targets, "planned_attempts": len(specs),
            "planned_by_form": dict(Counter(s["form"] for s in specs)), "schema_issues": schema,
            "lint_issues": lint, "usd_spent": 0.0}


def check_batch(label: str) -> str:
    if not BATCH_RE.match(label or ""):
        raise SystemExit(f"--batch must be pilot_1, pilot_2 or full_N, not {label!r}")
    return label


def check_out_dir(out_dir: Path) -> None:
    o = Path(out_dir).resolve()
    if CAL_ROOT.resolve() not in o.parents:
        raise SystemExit(f"--out-dir must be inside {CAL_ROOT.relative_to(ROOT)}/")
    bad = builder.check_out_dir(Path(out_dir))
    if bad:
        raise SystemExit("; ".join(bad))
    if o.exists() and any(o.iterdir()):
        raise SystemExit(f"--out-dir {out_dir} already exists and is not empty (no resume; pick a new directory)")
    r = subprocess.run(["git", "-C", str(ROOT), "check-ignore", "-q", str(o.relative_to(ROOT.resolve()))],
                       capture_output=True)
    if r.returncode != 0:
        raise SystemExit(f"--out-dir {out_dir} is not git-ignored")


CROSS_RETRIES = 3  # the OpenRouter client retries only a nonbilling 429; every other error still stops the run


def with_retries(chat: V2.ChatFn, retries: int) -> V2.ChatFn:
    """Wrap a chat function so every call uses `retries` attempts (V2._call always passes 1)."""
    def call(**kw):
        return chat(**{**kw, "retries": retries})
    return call


def parse_targets(text: str) -> dict[str, int]:
    """'algorithm=6,context_function=5,context_type=10' -> per-form targets (every form once, total > 0)."""
    out: dict[str, int] = {}
    for part in (text or "").split(","):
        name, _, value = part.strip().partition("=")
        if name not in FORMS or name in out or not value.strip().isdigit():
            raise ValueError(f"bad --targets entry {part!r}: need each of {FORMS} once as form=count")
        out[name] = int(value)
    if set(out) != set(FORMS) or sum(out.values()) < 1:
        raise ValueError(f"--targets must name each of {FORMS} with a positive total")
    return out


def attempt_worst_case_usd(model: str, author: list[dict], fallback_cross: bool) -> float:
    """DeepSeek author + blind (+ the fallback second solve) at 0% cache hit and full max_tokens."""
    from data_gen import deepseek_client as api
    copied = api.max_prompt_tokens_bound(author) + AUTHOR_MAX_TOKENS
    cost = (api.estimate_worst_case_request_cost_usd(model, author, AUTHOR_MAX_TOKENS)
            + api.estimate_cost_usd(model, 0, copied, BLIND_MAX_TOKENS))
    if fallback_cross:
        cost += api.estimate_cost_usd(FALLBACK_CROSS_MODEL, 0, copied, CROSS_MAX_TOKENS)
    return cost


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--batch", required=True, help="pilot_1, pilot_2 or full_N")
    ap.add_argument("--spec-level", choices=SPEC_LEVELS, default="core")
    ap.add_argument("--families", type=int, help=f"eligible families to keep (pilot default {PILOT_SIZE})")
    ap.add_argument("--targets", help="per-form targets for a continuation, e.g. algorithm=6,context_function=5,"
                                      "context_type=10 (overrides --families)")
    ap.add_argument("--max-attempts", type=int, help="attempt cap (default 8 per family)")
    ap.add_argument("--start-index", type=int, default=0)
    ap.add_argument("--model", choices=MODELS, default="deepseek-flash")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-usd", type=float, default=0.30, help="DeepSeek cap for this run")
    ap.add_argument("--prior-spend-usd", type=float, help="cumulative DeepSeek spend before this run (live runs)")
    ap.add_argument("--cumulative-cap-usd", type=float, default=5.0)
    ap.add_argument("--off-peak-only", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--cross-model", help="pinned OpenRouter model id (open weights, not DeepSeek or Qwen)")
    ap.add_argument("--cross-provider", help="comma-separated pinned provider order, no fallbacks")
    ap.add_argument("--cross-price-in", type=float, help="USD per million prompt tokens")
    ap.add_argument("--cross-price-out", type=float, help="USD per million completion tokens")
    ap.add_argument("--cross-max-usd", type=float, default=0.10, help="OpenRouter cap for this run")
    ap.add_argument("--cross-prior-spend-usd", type=float, help="cumulative OpenRouter spend before this run")
    ap.add_argument("--cross-cumulative-cap-usd", type=float, default=0.50)
    ap.add_argument("--cross-quantization", help="pinned provider precision filter, e.g. bf16 (optional)")
    ap.add_argument("--cross-reasoning-effort", choices=CROSS_REASONING_EFFORTS, default="low",
                    help="pinned OpenRouter reasoning effort, excluded from the reply ('none' sends no setting)")
    ap.add_argument("--cross-fallback-deepseek-pro", action="store_true",
                    help="use deepseek-v4-pro as the second solver (weaker independence, recorded)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    batch = check_batch(a.batch)
    if a.targets:
        try:
            targets = parse_targets(a.targets)
        except ValueError as e:
            ap.error(str(e))
        families = sum(targets.values())
    else:
        families = a.families if a.families is not None else (PILOT_SIZE if batch.startswith("pilot") else None)
        if families is None or families < 1:
            ap.error("--families must be positive (required for full batches)")
        targets = form_quotas(families)
    if a.start_index < 0 or (a.max_attempts is not None and a.max_attempts < 1) or a.workers < 1:
        ap.error("--start-index must be nonnegative; --max-attempts and --workers positive")
    fallback = a.cross_fallback_deepseek_pro
    cross_model = FALLBACK_CROSS_MODEL if fallback else (a.cross_model or "")
    if not a.dry_run:
        if a.prior_spend_usd is None:
            ap.error("--prior-spend-usd is required for live runs (cumulative cap guard)")
        if fallback and a.cross_model:
            ap.error("--cross-fallback-deepseek-pro and --cross-model are exclusive")
        if not fallback:
            if not a.cross_model:
                ap.error("live runs need --cross-model or --cross-fallback-deepseek-pro")
            if a.cross_price_in is None or a.cross_price_out is None:
                ap.error("--cross-price-in and --cross-price-out are required with --cross-model")
            if not a.cross_provider:
                ap.error("--cross-provider is required with --cross-model (pinned routing)")
            if a.cross_prior_spend_usd is None:
                ap.error("--cross-prior-spend-usd is required with --cross-model (OpenRouter cap guard)")
            if re.search(r"deepseek|qwen", a.cross_model, re.I):
                ap.error("--cross-model must come from neither the DeepSeek nor the Qwen family")
    check_out_dir(a.out_dir)
    cfg = TierRunConfig(a.out_dir, targets, a.max_attempts or 8 * families, a.spec_level, batch,
                        a.model, cross_model, not fallback, a.workers, start_index=a.start_index,
                        cross_max_tokens=cross_max_tokens(not fallback))
    if a.dry_run:
        summary = dry_run(cfg)
    else:
        cap = min(a.max_usd, a.cumulative_cap_usd - a.prior_spend_usd)
        if cap <= 0:
            raise SystemExit(f"no DeepSeek headroom: prior ${a.prior_spend_usd} vs cap ${a.cumulative_cap_usd}")
        from data_gen.deepseek_client import DeepSeekClient
        from data_gen.openrouter_client import OpenRouterClient
        _make_private_dir(a.out_dir)
        client = DeepSeekClient(max_budget_usd=cap, off_peak_only=a.off_peak_only,
                                budget_state_path=a.out_dir / "budget_state.json",
                                call_log_path=a.out_dir / "api_calls.jsonl")
        client.check_gates()
        orc = None
        if fallback:
            cross_chat = client.chat
        else:
            ocap = min(a.cross_max_usd, a.cross_cumulative_cap_usd - a.cross_prior_spend_usd)
            if ocap <= 0:
                raise SystemExit("no OpenRouter headroom")
            orc = OpenRouterClient(model=a.cross_model, price_in_per_m=a.cross_price_in,
                                   price_out_per_m=a.cross_price_out, max_budget_usd=ocap,
                                   provider_order=tuple(p.strip() for p in a.cross_provider.split(",") if p.strip()),
                                   budget_state_path=a.out_dir / "openrouter_budget_state.json",
                                   call_log_path=a.out_dir / "openrouter_calls.jsonl",
                                   reasoning=cross_reasoning(a.cross_reasoning_effort),
                                   quantizations=(a.cross_quantization,) if a.cross_quantization else None)
            cross_chat = with_retries(orc.chat, CROSS_RETRIES)
        screens = TierScreens()
        cross_bound = cross_messages("x" * (4 * AUTHOR_MAX_TOKENS + 1024))

        def afford(messages: list[dict], pending: int) -> bool:
            if client.remaining_budget_usd() < (pending + 1) * attempt_worst_case_usd(a.model, messages, fallback):
                return False
            return orc is None or orc.remaining_budget_usd() >= (pending + 1) * orc.worst_case_usd(
                cross_bound, cfg.cross_max_tokens)

        started = dt.datetime.now(dt.timezone.utc).isoformat()
        with V2.DockerExecutor(workers=a.workers) as ex:
            summary = run(cfg, chat=client.chat, cross_chat=cross_chat, executor=ex, screen=screens,
                          accept=screens.accept, can_afford=afford)
            summary["image"] = ex.image
        spent = client.usage.usd_spent
        summary.update(started_utc=started, finished_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                       run_cap_usd=cap, usd_spent=round(spent, 9), api=client.usage.to_dict(),
                       usage_by_role=client.usage_by_role, prior_spend_usd=a.prior_spend_usd,
                       cumulative_spend_usd=round(a.prior_spend_usd + spent, 9), off_peak_only=a.off_peak_only,
                       sft_tokenizer=screens.tokenizer_info, screens=screens.report())
        if orc is not None:
            summary.update(openrouter=orc.summary(), cross_prior_spend_usd=a.cross_prior_spend_usd,
                           cross_cumulative_spend_usd=round(a.cross_prior_spend_usd + orc.usd_spent, 9))
    with _open_private(a.out_dir / "summary.json") as f:
        f.write(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    _tighten_private_files(a.out_dir)
    print(json.dumps({k: v for k, v in summary.items() if k != "retained_ids"}, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
