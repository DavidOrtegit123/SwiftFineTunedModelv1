"""Round 4 calibrated measurement tier: the numbers the brief fixes, as code (pure, offline).

Brief: docs/ROUND4_OPUS_CALIBRATED_TIER.md. Every gate that later stages apply reads its numbers from here:
the form mix, split sizes, the pilot band rule, per-difficulty lint limits and the lint itself. Lint is a construction
gate: a failing task is excluded, never repaired. Lint reads Swift as text only; the compiler in the Docker sandbox is
the only Swift validator.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction

TIER_VERSION = "r4-cal-tier-v1"
FORMS: tuple[str, ...] = ("algorithm", "context_function", "context_type")
FORM_SHARES: dict[str, int] = {"algorithm": 4, "context_function": 3, "context_type": 3}  # per 10 families
FORM_TRACK: dict[str, str] = {"algorithm": "algo_unit", "context_function": "context_unit",
                              "context_type": "context_unit"}
SPLITS: tuple[str, ...] = ("dev_cal", "sealed_cal")
BAND: tuple[Fraction, Fraction] = (Fraction(15, 100), Fraction(50, 100))  # pooled stock pass@1, inclusive
PILOT_SIZE = 40
TARGET_PER_SPLIT = 100
MIN_PER_SPLIT = 80
MAX_PILOT_ROUNDS = 2
MIN_CHECKS = 3
SPEC_LEVELS: tuple[str, ...] = ("core", "basic", "harder")


class TierSpecError(ValueError):
    """A request outside what the brief allows (unknown form, shortage, invalid pilot count)."""


@dataclass(frozen=True)
class Limits:
    max_solution_lines: int
    max_checks: int
    forbidden_tokens: tuple[str, ...] = ()


DIFFICULTY_LIMITS: dict[str, Limits] = {
    "basic": Limits(12, 5, ("associatedtype", "where")),
    "core": Limits(20, 8),
    "medium": Limits(30, 10),
}


def slot_difficulty(spec_level: str, form_index: int) -> str:
    """core and basic apply to every slot; harder makes every second slot of each form medium."""
    if spec_level == "core":
        return "core"
    if spec_level == "basic":
        return "basic"
    if spec_level == "harder":
        return "medium" if form_index % 2 else "core"
    raise TierSpecError(f"unknown spec level {spec_level!r}; expected one of {SPEC_LEVELS}")


# ---------------------------------------------------------------------------------------------- sizes

def form_quotas(n: int) -> dict[str, int]:
    """Largest-remainder split of n families by FORM_SHARES; ties go to the earlier form."""
    if n < 0:
        raise TierSpecError("family count must be nonnegative")
    total = sum(FORM_SHARES.values())
    base = {f: n * FORM_SHARES[f] // total for f in FORMS}
    rem = sorted(FORMS, key=lambda f: (-(n * FORM_SHARES[f] % total), FORMS.index(f)))
    for f in rem[:n - sum(base.values())]:
        base[f] += 1
    return base


def tier_split_quotas(available: dict[str, int], target: int = TARGET_PER_SPLIT,
                      minimum: int = MIN_PER_SPLIT) -> dict[str, dict[str, int]]:
    """Per-split form quotas for the largest size in [minimum, target] the available families can fill twice."""
    for n in range(target, minimum - 1, -1):
        q = form_quotas(n)
        if all(2 * q[f] <= int(available.get(f, 0)) for f in FORMS):
            return {s: dict(q) for s in SPLITS}
    need = form_quotas(minimum)
    short = {f: 2 * need[f] - int(available.get(f, 0)) for f in FORMS if 2 * need[f] > int(available.get(f, 0))}
    raise TierSpecError(f"cannot fill {minimum} families per split; short by form: {short}")


# ---------------------------------------------------------------------------------------------- pilot band

def band_decision(passes: int, draws: int, pilot_round: int) -> str:
    """accept | easier | harder | stop. Edges are inside the band; a second miss stops."""
    if not (1 <= pilot_round <= MAX_PILOT_ROUNDS):
        raise TierSpecError(f"pilot round must be 1..{MAX_PILOT_ROUNDS}")
    if draws <= 0 or not (0 <= passes <= draws):
        raise TierSpecError(f"invalid pilot counts: {passes}/{draws}")
    rate = Fraction(passes, draws)
    if BAND[0] <= rate <= BAND[1]:
        return "accept"
    if pilot_round >= MAX_PILOT_ROUNDS:
        return "stop"
    return "easier" if rate < BAND[0] else "harder"


def next_spec_level(decision: str) -> str:
    return {"easier": "basic", "harder": "harder"}[decision]


# ---------------------------------------------------------------------------------------------- lint

_ASSERT_RE = re.compile(r"\bassert\s*\(")
_FORBIDDEN_API_RE = re.compile(
    r"(?m)^\s*import\s|\b(?:UIKit|SwiftUI|AppKit|Combine|XCTest|URLSession|FileManager|ProcessInfo|CommandLine|"
    r"DispatchQueue|OperationQueue|NotificationCenter|UserDefaults|arc4random\w*|readLine|getenv|setenv)\b|"
    r"\bThread\.|\bDate\s*\(\s*\)|\.random\b|\brandom\s*\(|\bTask\s*\{|\bTask\.(?:detached|sleep)\b|"
    r"\b(?:exit|abort|sleep|usleep)\s*\(")
_TESTS_ONLY_FORBIDDEN_RE = re.compile(r"\b(?:fatalError|precondition|preconditionFailure|assertionFailure)\s*\(")
_OUTPUT_RE = re.compile(r"\b(?:print|debugPrint|dump)\s*\(")
_TEST_LINE_FORBIDDEN_STARTS = ("for ", "for(", "while ", "while(", "repeat", "if ", "if(", "guard ", "switch ",
                               "func ", "struct ", "class ", "final ", "enum ", "extension ", "protocol ", "actor ",
                               "import ", "@", "defer", "return")


def count_checks(tests: str) -> int:
    return len(_ASSERT_RE.findall(tests or ""))


def code_lines(code: str) -> int:
    """Lines that are neither blank nor only a `//` comment."""
    return sum(1 for ln in (code or "").splitlines() if ln.strip() and not ln.strip().startswith("//"))


def _test_line_ok(line: str) -> bool:
    s = line.strip()
    if not s or s.startswith("//"):
        return True
    if _OUTPUT_RE.match(s):
        return False
    return not s.startswith(_TEST_LINE_FORBIDDEN_STARTS)


def lint_sections(sec: dict[str, str], form: str, difficulty: str) -> list[str]:
    """Sorted rejection reasons (empty when clean). Shape and text checks only."""
    if form not in FORMS:
        raise TierSpecError(f"unknown form {form!r}")
    if difficulty not in DIFFICULTY_LIMITS:
        raise TierSpecError(f"unknown difficulty {difficulty!r}")
    lim = DIFFICULTY_LIMITS[difficulty]
    out: set[str] = set()
    tests, solution, context = sec.get("TESTS", ""), sec.get("SOLUTION", ""), sec.get("CONTEXT", "")
    n = count_checks(tests)
    if n < MIN_CHECKS:
        out.add("too_few_checks")
    if n > lim.max_checks:
        out.add("too_many_checks")
    if code_lines(solution) > lim.max_solution_lines:
        out.add("solution_too_long")
    if not all(_test_line_ok(ln) for ln in tests.splitlines()):
        out.add("test_not_assert_or_setup")
    code = {k: sec.get(k, "") for k in ("CONTEXT", "HEADER", "SOLUTION", "TESTS", "WRONG")}
    if any(_FORBIDDEN_API_RE.search(v) for v in code.values()):
        out.add("forbidden_api")
    if _TESTS_ONLY_FORBIDDEN_RE.search(tests) or any(_OUTPUT_RE.search(code[k]) for k in ("SOLUTION", "TESTS")):
        out.add("forbidden_api")
    for tok in lim.forbidden_tokens:
        if any(re.search(rf"\b{re.escape(tok)}\b", code[k]) for k in ("CONTEXT", "HEADER", "SOLUTION")):
            out.add(f"level_forbidden_{tok}")
    if form == "algorithm" and context.strip():
        out.add("algorithm_with_context")
    if form != "algorithm" and not context.strip():
        out.add("context_missing")
    return sorted(out)
