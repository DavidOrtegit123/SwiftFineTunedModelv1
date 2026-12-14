"""Additive Round 4 §2 quality-gate checks for Batch 10+ (preserves pinned round4_quality_gate.py untouched).

Adds two review-tier / contradiction checks required after Batch 9 review:
1. `contradictory_declaration_ownership` (positive control: `r4_q2_001624`):
   Flags when task prose instructs the solver to define/implement a protocol, struct, enum,
   class, actor, or protocol extension that is already supplied in `===CONTEXT===`
   (which forbids repeating supplied declarations).
2. `access_level_contradiction` (positive control: `r4_q2_001626`):
   Flags when task prose explicitly specifies an access level (`public`/`open`/`fileprivate`)
   on an initializer, method, property, or type declaration that is omitted from the solution
   (or conflicts with an internal conformed protocol/type in context).

Also provides an updated Track A system prompt (`R4_TRACK_A_SYSTEM_PROMPT_V2`) and
Batch 10 context contract addressing the four Batch 9 compiler diagnostics:
- ambiguous empty collection literals (explicit element types),
- ArraySlice construction/indexing (never assume 0-based indices),
- throwing assertions (explicit failure assertions inside `do { try ... } catch`),
- optional tuple comparisons / bindings (explicit unwrapping or field assertions).
"""
from __future__ import annotations

import re
from typing import Any

from data_gen.round4_quality_gate import (
    GateFinding,
    QualityGateResult,
    R4_TRACK_A_SYSTEM_PROMPT,
    _extract_protocol_and_type_bodies,
    _extract_target_type,
    _strip_comments_and_strings,
    check_parsed_task,
    extract_sections_from_user_prompt,
    strip_fences,
)

# ---------------------------------------------------------------------------
# Revised Track A System Prompt V2 (Batch 10+, preserves V1 in round4_quality_gate.py)
# ---------------------------------------------------------------------------

R4_TRACK_A_SYSTEM_PROMPT_V2 = (
    R4_TRACK_A_SYSTEM_PROMPT
    + """
4. Ownership, visibility & Swift 5 test hygiene:
   - Never ask in ===TASK=== to define/provide declarations already in ===CONTEXT===; ask ONLY for ===ENTRYPOINT===. Keep all declarations internal (do not request `public` on internal protocols).
   - In tests: type empty collections explicitly (`[Int]()`), slice via `let s: ArraySlice<Int> = arr[1..<3]`, never write `assert(try ...)` (use `do/catch` + `assertionFailure`), and unwrap optional tuples before asserting."""
)


# ---------------------------------------------------------------------------
# New Review Checks (001624 & 001626 Positive Controls)
# ---------------------------------------------------------------------------

_DEFINE_DECL_RE = re.compile(
    r"\b(?:define|create|declare|implement|write)\s+"
    r"(?:a\s+|an\s+|the\s+)?"
    r"(?:(?:public|internal|final|indirect)\s+)*"
    r"(protocol|struct|enum|class|actor)\s+`?([A-Z][A-Za-z0-9_]*)`?",
    re.I,
)

_DEFINE_PROTO_EXT_RE = re.compile(
    r"\b(?:provide|define|write|add|implement)\s+(?:a\s+|an\s+|the\s+)?"
    r"protocol\s+extension(?:\s+default\s+implementation)?\b",
    re.I,
)

_CONTEXT_EXT_RE = re.compile(r"\bextension\s+([A-Z][A-Za-z0-9_]*)\b")


def check_contradictory_declaration_ownership(
    *,
    track: str,
    task: str,
    context: str,
    entrypoint: str,
    user_prompt: str | None = None,
) -> list[GateFinding]:
    """Detect when task prose asks to define a declaration already supplied in ===CONTEXT===."""
    if track != "context_unit" or not context or context.strip().upper() == "NONE":
        return []
    findings: list[GateFinding] = []
    ctx_decls = _extract_protocol_and_type_bodies(context)
    _, target_name, _ = _extract_target_type(entrypoint)

    # Check if prompt asks to define/declare/create a nominal type or protocol already in context
    seen_names: set[str] = set()
    for m in _DEFINE_DECL_RE.finditer(task):
        decl_kind = m.group(1).lower()
        decl_name = m.group(2)
        if decl_name == target_name or decl_name in seen_names:
            continue
        if decl_name in ctx_decls:
            ctx_kind = ctx_decls[decl_name][0].lower()
            if ctx_kind == decl_kind or ctx_kind in ("protocol", "struct", "enum", "class", "actor"):
                seen_names.add(decl_name)
                findings.append(
                    GateFinding(
                        rule="contradictory_declaration_ownership",
                        severity="review",
                        defect_class="contradictory_declaration_ownership",
                        detail=(
                            f"Task prose instructs defining `{decl_kind} {decl_name}`, "
                            f"but `{decl_name}` is already supplied in CONTEXT (which forbids repeating it)."
                        ),
                    )
                )

    # Check if prompt asks to provide a protocol extension already supplied in context
    ctx_clean = _strip_comments_and_strings(context)
    ctx_extensions = set(_CONTEXT_EXT_RE.findall(ctx_clean))
    if ctx_extensions and _DEFINE_PROTO_EXT_RE.search(task):
        supplied_protos = {
            name for name, (k, _) in ctx_decls.items() if k == "protocol" and name in ctx_extensions
        }
        if supplied_protos:
            findings.append(
                GateFinding(
                    rule="contradictory_declaration_ownership",
                    severity="review",
                    defect_class="contradictory_declaration_ownership",
                    detail=(
                        f"Task prose asks to provide a protocol extension default implementation, "
                        f"but extension(s) for {sorted(supplied_protos)} are already supplied in CONTEXT."
                    ),
                )
            )

    return findings


_TASK_PUBLIC_INIT_RE = re.compile(r"\b(public|open)\s+init([?!]?)\s*\(")
_TASK_PUBLIC_MEMBER_RE = re.compile(
    r"\b(public|open)\s+(?:(?:static|mutating|nonmutating)\s+)*(func|var|let)\s+([A-Za-z_]\w*)"
)
_TASK_PUBLIC_TYPE_RE = re.compile(
    r"\b(public|open)\s+(?:final\s+)?(struct|class|actor|enum|protocol)\s+([A-Z][A-Za-z0-9_]*)"
)


def check_access_level_contradiction(
    *,
    track: str,
    task: str,
    context: str,
    entrypoint: str,
    solution: str,
) -> list[GateFinding]:
    """Detect requested access levels (`public`/`open`) missing in solution or conflicting with internal context."""
    if track != "context_unit":
        return []
    findings: list[GateFinding] = []
    sol_clean = _strip_comments_and_strings(strip_fences(solution))
    ctx_clean = _strip_comments_and_strings(strip_fences(context)) if context and context != "NONE" else ""
    _, target_name, conformed_protos = _extract_target_type(entrypoint)

    # 1. Task requires `public init(...)` / `open init(...)` -> solution must declare it with that access level
    for m in _TASK_PUBLIC_INIT_RE.finditer(task):
        access, opt = m.group(1), m.group(2)
        if not re.search(rf"\b{access}\s+init{re.escape(opt)}\s*\(", sol_clean):
            findings.append(
                GateFinding(
                    rule="access_level_contradiction",
                    severity="review",
                    defect_class="access_level_contradiction",
                    detail=(
                        f"Task prose specifies `{access} init{opt}(...)`, "
                        f"but solution omits `{access}` on initializer."
                    ),
                )
            )
            break

    # 2. Task requires `public func/var/let <name>` -> solution must declare it with that access level
    for m in _TASK_PUBLIC_MEMBER_RE.finditer(task):
        access, kind, name = m.group(1), m.group(2), m.group(3)
        if not re.search(
            rf"\b{access}\s+(?:(?:static|mutating|nonmutating)\s+)*{kind}\s+{re.escape(name)}\b",
            sol_clean,
        ):
            findings.append(
                GateFinding(
                    rule="access_level_contradiction",
                    severity="review",
                    defect_class="access_level_contradiction",
                    detail=(
                        f"Task prose specifies `{access} {kind} {name}`, "
                        f"but solution omits `{access}` on `{name}`."
                    ),
                )
            )
            break

    # 3. Task requires `public <type>` -> solution must declare it public AND conformed context protocols cannot be internal
    for m in _TASK_PUBLIC_TYPE_RE.finditer(task):
        access, kind, tname = m.group(1), m.group(2), m.group(3)
        if target_name and tname == target_name:
            if not re.search(rf"\b{access}\s+(?:final\s+)?{kind}\s+{re.escape(tname)}\b", sol_clean):
                findings.append(
                    GateFinding(
                        rule="access_level_contradiction",
                        severity="review",
                        defect_class="access_level_contradiction",
                        detail=(
                            f"Task prose specifies `{access} {kind} {tname}`, "
                            f"but solution omits `{access}` on `{tname}`."
                        ),
                    )
                )
            for proto in conformed_protos:
                if re.search(rf"\bprotocol\s+{re.escape(proto)}\b", ctx_clean) and not re.search(
                    rf"\b(?:public|open)\s+protocol\s+{re.escape(proto)}\b", ctx_clean
                ):
                    findings.append(
                        GateFinding(
                            rule="access_level_contradiction",
                            severity="review",
                            defect_class="access_level_contradiction",
                            detail=(
                                f"Task requests `{access} {kind} {tname}`, "
                                f"but conformed protocol `{proto}` in CONTEXT is internal."
                            ),
                        )
                    )
                    break

    return findings


def check_parsed_task_v2(
    *,
    track: str,
    task: str,
    context: str,
    entrypoint: str,
    solution: str,
    tests: str,
    user_prompt: str | None = None,
) -> QualityGateResult:
    """Run pinned v1 quality gate PLUS Batch 10+ ownership and access-level review checks."""
    base_res = check_parsed_task(
        track=track,
        task=task,
        context=context,
        entrypoint=entrypoint,
        solution=solution,
        tests=tests,
        user_prompt=user_prompt,
    )
    extra: list[GateFinding] = []
    extra.extend(
        check_contradictory_declaration_ownership(
            track=track,
            task=task,
            context=context,
            entrypoint=entrypoint,
            user_prompt=user_prompt,
        )
    )
    extra.extend(
        check_access_level_contradiction(
            track=track,
            task=task,
            context=context,
            entrypoint=entrypoint,
            solution=solution,
        )
    )
    all_findings = list(base_res.findings) + extra
    if any(f.severity == "reject" for f in all_findings):
        status = "reject"
    elif all_findings:
        status = "review"
    else:
        status = "pass"
    return QualityGateResult(status=status, findings=all_findings)


def check_sft_record_v2(record: dict[str, Any]) -> QualityGateResult:
    """Convenience wrapper running `check_parsed_task_v2` on an existing Round 4 SFT record."""
    track = record["track"]
    user_prompt = record["user"]
    task, ctx_from_prompt, entry = extract_sections_from_user_prompt(user_prompt, track)
    ctx = record.get("context", ctx_from_prompt)
    return check_parsed_task_v2(
        track=track,
        task=task,
        context=ctx,
        entrypoint=entry,
        solution=record["assistant"],
        tests=record["tests"],
        user_prompt=user_prompt,
    )
