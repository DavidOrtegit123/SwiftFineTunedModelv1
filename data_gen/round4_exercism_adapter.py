"""Round 4 §2 `exercism/swift` train_only sample adapter (offline, $0). Never grants clearance or holdout use.

Reads only the pinned, read-only local snapshot of `exercism/swift` (MIT). Every record it emits is tagged
`train_only=True`, `holdout_eligible=False`, `source="exercism_swift"`, with the pinned commit and license.

Pieces:

* **Snapshot pin.** The commit SHA (read from `.git` without running git) and the `LICENSE` SHA-256 are verified
  before any exercise is read; a mismatch stops the run.
* **Swift lexer.** `mask_swift` blanks comments and string literals (including raw, multi-line and interpolated
  strings) so braces, attributes and macros are found only in code. `split_items` splits a range into top-level
  items; `parse_decl` classifies one item.
* **Translator.** `translate_tests` turns an Exercism `swift-testing` target (`@Suite`, `@Test`, `#expect`,
  `#expect(throws:)`, `#require`, `Issue.record`) into a standalone top-level harness for the single-file
  `eval/sandbox.py` pipeline. `.enabled(if: RUNALL)` is dropped so every `@Test` runs. Anything it cannot translate
  faithfully (another trait, parameterized or async tests, nested suites, other macros, other imports, XCTest)
  fails closed with a diagnostic. The harness counts tests and expectations and exits 1 unless every parsed test
  ran, at least one expectation ran and none failed; the assembler then prints the per-job secret marker on a
  fresh line (`scripts.colab_phase1_data.assemble_unit_test_swift`, Round 4 marker policy v2).
* **Classification.** `native_context` (editor files or complete stub declarations reused verbatim by the
  reference), `splittable_context` (data-only reference declarations: error enums, protocols, typealiases,
  case-only enums, stored-property structs), `algo_unit`, `unsuitable` (with reason). No Swift is hand-written:
  context and solution are verbatim extractions of the MIT reference, the entry point is the reference API with
  bodies removed.
* **Sample.** Up to 20 context candidates, one per family, ordered by target-topic coverage then
  `sha256("r4-exercism-sample-v1|<slug>")`. Docker `swift:6.4` only (2 positive runs, starter-stub and
  `fatalError`-body negative controls), detector v2 with the frozen preparation, v3 / Round 4 overlap, tokens.

    uv run python -m data_gen.round4_exercism_adapter catalog      # static 124-exercise audit, no Docker
    uv run python -m data_gen.round4_exercism_adapter sample       # + Docker, detector v2, overlap
    uv run --offline --with transformers python -m data_gen.round4_exercism_adapter tokens
    uv run --offline --with transformers python -m data_gen.round4_exercism_adapter ingest [--reuse-docker]

* **Ingest (checkpoint 15).** Every statically usable exercise: Docker 2x + both negative controls, held-out dedup
  and detector v2 on both the SFT and the RL row (worst result wins; a leakage hit blocks the whole family), exact
  tokens, v3 / Round 4 overlap (reported, not gated). Only rows passing every gate are emitted, tagged with
  `context_quality` (`algo_unit` / `rich_context` / `thin_error_enum_context`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "data/synth/round4/external_sources/exercism_swift"
PINNED_COMMIT = "0e5bba8da35d614cf0ee28c23d7edcf28a49262d"
LICENSE_SHA256 = "e52f804e74f0fbd34e8927962319df346166b8194094309a0aee318693df44df"
OUT_DIR = ROOT / "data/synth/round4/checkpoint14_exercism_sample"
ADAPTER_VERSION = "r4-exercism-adapter-v1"
SAMPLE_SALT = "r4-exercism-sample-v1"
SAMPLE_SIZE = 20
SOURCE = "exercism_swift"
LICENSE = "MIT"
SYSTEM_PROMPT = "You are an expert Swift programmer."
TOKENIZER_DIR = ROOT / "checkpoints/release/bf16"
MAX_SEQ_LEN = 2048

TARGET_TOPICS = ("foundation_codable", "errors_optionals", "value_semantics", "collections", "protocols_generics",
                 "concurrency", "multi_type")


class SnapshotError(SystemExit):
    pass


# ---------------------------------------------------------------- snapshot pin

def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_text(s: str) -> str:
    return sha256_bytes(s.encode("utf-8"))


def read_head_sha(root: Path) -> str:
    """HEAD commit of a checkout, read from `.git` files (no git process, no network)."""
    git = root / ".git"
    if git.is_file():  # worktree indirection
        git = (root / git.read_text().split(":", 1)[1].strip()).resolve()
    head = git / "HEAD"
    if not head.is_file():
        raise SnapshotError(f"snapshot has no .git/HEAD: {root}")
    h = head.read_text().strip()
    if not h.startswith("ref:"):
        return h
    ref = h.split(":", 1)[1].strip()
    loose = git / ref
    if loose.is_file():
        return loose.read_text().strip()
    packed = git / "packed-refs"
    if packed.is_file():
        for line in packed.read_text().splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[1] == ref:
                return parts[0]
    raise SnapshotError(f"cannot resolve {ref} in {git}")


def verify_snapshot(root: Path = SNAPSHOT, commit: str = PINNED_COMMIT, license_sha: str = LICENSE_SHA256) -> dict:
    """Fail closed unless the snapshot is at the pinned commit and carries the pinned MIT license."""
    if not root.is_dir():
        raise SnapshotError(f"snapshot missing: {root}")
    got = read_head_sha(root)
    if got != commit:
        raise SnapshotError(f"snapshot commit mismatch: {got} != {commit}, stop")
    lic = root / "LICENSE"
    if not lic.is_file():
        raise SnapshotError("snapshot LICENSE missing, stop")
    lsha = sha256_bytes(lic.read_bytes())
    if lsha != license_sha:
        raise SnapshotError(f"snapshot LICENSE sha256 mismatch: {lsha}, stop")
    if "MIT License" not in lic.read_text(errors="replace")[:200]:
        raise SnapshotError("snapshot LICENSE is not MIT, stop")
    return {"commit": got, "license_sha256": lsha, "license": LICENSE}


# ---------------------------------------------------------------- Swift lexer

RAW_OPEN = re.compile(r'(#*)("""|")')


def _scan_string(src: str, i: int) -> int:
    """Index just past the string literal starting at `i` (`"`, `\"\"\"` or a `#`-raw form)."""
    n = len(src)
    m = RAW_OPEN.match(src, i)
    if not m:
        return i + 1
    hashes, delim = m.group(1), m.group(2)
    multi = delim == '"""'
    k = m.end()
    close = delim + hashes
    esc = "\\" + hashes
    while k < n:
        if src.startswith(esc, k):
            k2 = k + len(esc)
            if k2 < n and src[k2] == "(":
                k = _scan_interpolation(src, k2 + 1)
                continue
            k = k2 + 1
            continue
        if src.startswith(close, k):
            return k + len(close)
        if not multi and src[k] == "\n":
            return k
        k += 1
    return n


def _scan_interpolation(src: str, k: int) -> int:
    depth, n = 1, len(src)
    while k < n:
        c = src[k]
        if c == '"' or (c == "#" and RAW_OPEN.match(src, k) and RAW_OPEN.match(src, k).group(1)):
            k = _scan_string(src, k)
            continue
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return k + 1
        k += 1
    return n


def lex_spans(src: str) -> list[tuple[str, int, int]]:
    """(kind, start, end) of every comment and string literal, in order; kind is "comment" or "string"."""
    spans: list[tuple[str, int, int]] = []
    n, i = len(src), 0
    while i < n:
        c = src[i]
        if src.startswith("//", i):
            j = src.find("\n", i)
            j = n if j < 0 else j
            spans.append(("comment", i, j))
            i = j
            continue
        if src.startswith("/*", i):
            depth, j = 1, i + 2
            while j < n and depth:
                if src.startswith("/*", j):
                    depth, j = depth + 1, j + 2
                elif src.startswith("*/", j):
                    depth, j = depth - 1, j + 2
                else:
                    j += 1
            spans.append(("comment", i, j))
            i = j
            continue
        if c == '"' or (c == "#" and (m := RAW_OPEN.match(src, i)) and m.group(1)):
            j = _scan_string(src, i)
            spans.append(("string", i, j))
            i = j
            continue
        i += 1
    return spans


def mask_swift(src: str) -> str:
    """Same-length copy with comments and string-literal interiors blanked (newlines kept)."""
    out = list(src)
    for kind, a, b in lex_spans(src):
        lo, hi = (a, b) if kind == "comment" else (a + 1, b - 1)
        for k in range(lo, hi):
            if out[k] != "\n":
                out[k] = " "
    return "".join(out)


def strip_comments(src: str) -> str:
    """Source with comments removed (newlines inside block comments kept, string literals untouched)."""
    out, last = [], 0
    for kind, a, b in lex_spans(src):
        if kind != "comment":
            continue
        out.append(src[last:a])
        out.append("\n" * src.count("\n", a, b) or " ")
        last = b
    out.append(src[last:])
    return "".join(out)


CONT_START = re.compile(r"^\s*(?:[.{?:=]|->|&&|\|\||[+\-*/%]|where\b|throws\b|rethrows\b|async\b|else\b)")
CONT_END = re.compile(r"(?:[=,(\[:]|->|&&|\|\||[+\-*/%])\s*$")
ATTR_ONLY = re.compile(r"^(?:@\w+(?:\s*\(.*\))?\s*)+$", re.S)


@dataclass
class Item:
    start: int
    end: int


def _match_close(m: str, i: int, open_c: str, close_c: str) -> int:
    depth = 0
    for k in range(i, len(m)):
        if m[k] == open_c:
            depth += 1
        elif m[k] == close_c:
            depth -= 1
            if depth == 0:
                return k
    return -1


def split_items(m: str, start: int = 0, end: int | None = None) -> list[Item]:
    """Top-level items of masked source `m` in [start, end)."""
    end = len(m) if end is None else end
    items: list[Item] = []
    i = start
    while i < end:
        while i < end and m[i] in " \t\r\n;":
            i += 1
        if i >= end:
            break
        s = i
        brace = paren = 0
        while i < end:
            c = m[i]
            if c in "([":
                paren += 1
            elif c in ")]":
                paren -= 1
            elif c == "{":
                brace += 1
            elif c == "}":
                brace -= 1
                if brace == 0 and paren == 0:
                    eol = m.find("\n", i)
                    eol = end if eol < 0 or eol > end else eol
                    rest = m[i + 1:eol]
                    if rest.strip() and re.match(r"\s*(?:[(.\[]|else\b)", rest):
                        i += 1
                        continue
                    i += 1
                    break
            elif c == ";" and brace == 0 and paren == 0:
                break
            elif c == "\n" and brace == 0 and paren == 0:
                text = m[s:i].strip()
                nxt = m[i + 1:end].lstrip("\n")
                nxt_line = nxt.split("\n", 1)[0]
                last_word = re.findall(r"[A-Za-z_]\w*$", text)
                dangling = bool(last_word) and (last_word[0] in KINDS or last_word[0] in MODIFIERS)
                if (not text or ATTR_ONLY.match(text) or CONT_END.search(text) or CONT_START.match(nxt_line)
                        or dangling):
                    i += 1
                    continue
                break
            i += 1
        items.append(Item(s, min(i, end)))
        i = min(i, end) + 1 if i < end and m[i] in ";\n" else i
    return items


MODIFIERS = {"public", "private", "fileprivate", "internal", "open", "final", "static", "mutating", "nonmutating",
             "override", "indirect", "convenience", "required", "lazy", "weak", "unowned", "nonisolated",
             "dynamic", "prefix", "postfix", "infix", "package", "optional", "consuming", "borrowing"}
KINDS = {"import", "struct", "class", "enum", "protocol", "actor", "extension", "func", "let", "var", "typealias",
         "init", "subscript", "case", "precedencegroup", "operator", "deinit", "associatedtype", "macro"}
TYPE_KINDS = {"struct", "class", "enum", "protocol", "actor", "extension"}


@dataclass
class Decl:
    kind: str
    name: str
    start: int
    end: int
    attrs: list[tuple[str, str]] = field(default_factory=list)  # (name, raw args text or "")
    modifiers: list[str] = field(default_factory=list)
    body: tuple[int, int] | None = None  # interior of the `{...}` body, if any
    header_end: int = 0  # index of the body's `{` (or end)


def parse_decl(src: str, m: str, it: Item) -> Decl:
    """Attributes, modifiers, kind, name and body span of one item."""
    i, attrs, mods = it.start, [], []
    n = it.end
    while True:
        while i < n and m[i] in " \t\r\n":
            i += 1
        if i < n and m[i] == "@":
            am = re.match(r"@([A-Za-z_]\w*)", m[i:n])
            if not am:
                break
            j = i + am.end()
            k = j
            while k < n and m[k] in " \t":
                k += 1
            args = ""
            if k < n and m[k] == "(" and am.group(1) not in ("escaping", "autoclosure", "Sendable"):
                close = _match_close(m, k, "(", ")")
                if close < 0:
                    break
                args = src[k + 1:close]
                j = close + 1
            attrs.append((am.group(1), args))
            i = j
            continue
        wm = re.match(r"([A-Za-z_]\w*)(\s*\(\s*unsafe\s*\))?", m[i:n])
        if not wm:
            break
        w = wm.group(1)
        if w in MODIFIERS:
            mods.append(w)
            i += wm.end()
            continue
        if w == "class" and re.match(r"class\s+(?:func|var|let|subscript)\b", m[i:n]):
            mods.append("class")
            i += len("class")
            continue
        break
    km = re.match(r"([A-Za-z_]\w*)", m[i:n])
    kind = km.group(1) if km and km.group(1) in KINDS else "stmt"
    name = ""
    if kind not in ("stmt",):
        rest = m[i + len(kind):n]
        nm = re.match(r"\s*([^\s(<:{=,]+)", rest)
        name = nm.group(1) if nm and kind not in ("init", "deinit", "subscript") else kind
    body = None
    header_end = n
    if kind in TYPE_KINDS | {"func", "init", "deinit", "subscript", "var", "let", "precedencegroup"}:
        # the body is the first top-level `{` after the parameter list (ignoring braces nested in parens/brackets)
        paren = 0
        for k in range(i, n):
            c = m[k]
            if c in "([":
                paren += 1
            elif c in ")]":
                paren -= 1
            elif c == "{" and paren == 0:
                if kind in ("var", "let") and "=" in m[i:k]:
                    break  # stored property initialised with a closure: no accessor body
                close = _match_close(m, k, "{", "}")
                if close > 0:
                    body = (k + 1, close)
                    header_end = k
                break
    return Decl(kind, name, it.start, it.end, attrs, mods, body, header_end)


def decls(src: str, m: str | None = None, start: int = 0, end: int | None = None) -> list[Decl]:
    m = mask_swift(src) if m is None else m
    return [parse_decl(src, m, it) for it in split_items(m, start, end)]


def norm_code(s: str) -> str:
    return " ".join(mask_swift(s).split()) if s else ""


def norm_decl_text(s: str) -> str:
    """Whitespace- and comment-insensitive text (string contents kept)."""
    return " ".join(strip_comments(s).split())


# ---------------------------------------------------------------- swift-testing translator

SHIM = r'''// ---- r4 exercism harness shim (swift-testing -> standalone; generated by round4_exercism_adapter) ----
nonisolated(unsafe) var __r4Failures = 0
nonisolated(unsafe) var __r4Expectations = 0
nonisolated(unsafe) var __r4TestsRun = 0
nonisolated(unsafe) var __r4CurrentTest = ""

func __r4Fail(_ what: String, _ line: Int) {
    __r4Failures += 1
    print("R4EXM_FAIL \(__r4CurrentTest) line \(line): \(what)")
}

func __r4Expect(_ condition: @autoclosure () throws -> Bool, _ comment: @autoclosure () -> String? = nil,
                line: Int = #line) {
    __r4Expectations += 1
    do { if try !condition() { __r4Fail("expectation failed \(comment() ?? "")", line) } }
    catch { __r4Fail("expectation threw \(error)", line) }
}

@discardableResult
func __r4Require<T>(_ value: @autoclosure () throws -> T?, _ comment: @autoclosure () -> String? = nil,
                    line: Int = #line) throws -> T {
    __r4Expectations += 1
    guard let v = try value() else {
        __r4Fail("required value was nil \(comment() ?? "")", line)
        throw __R4RequireFailure()
    }
    return v
}

func __r4Require(_ condition: @autoclosure () throws -> Bool, _ comment: @autoclosure () -> String? = nil,
                 line: Int = #line) throws {
    __r4Expectations += 1
    if try !condition() {
        __r4Fail("requirement failed \(comment() ?? "")", line)
        throw __R4RequireFailure()
    }
}

struct __R4RequireFailure: Error {}

func __r4IssueRecord(_ comment: String = "", line: Int = #line) {
    __r4Fail("Issue.record \(comment)", line)
}

@discardableResult
func __r4ExpectThrows<E: Error & Equatable, R>(_ expected: E, _ comment: @autoclosure () -> String? = nil,
                                              line: Int = #line, _ body: () throws -> R) -> (any Error)? {
    __r4Expectations += 1
    do { _ = try body(); __r4Fail("expected error \(expected) but nothing was thrown", line); return nil }
    catch {
        if let e = error as? E, e == expected { return error }
        __r4Fail("expected error \(expected) but got \(error)", line)
        return error
    }
}

@discardableResult
func __r4ExpectThrows<E: Error, R>(_ type: E.Type, _ comment: @autoclosure () -> String? = nil,
                                   line: Int = #line, _ body: () throws -> R) -> (any Error)? {
    __r4Expectations += 1
    do { _ = try body(); __r4Fail("expected \(type) but nothing was thrown", line); return nil }
    catch {
        if error is E { return error }
        __r4Fail("expected \(type) but got \(error)", line)
        return error
    }
}

func __r4ExpectThrows<R>(_ type: Never.Type, _ comment: @autoclosure () -> String? = nil,
                         line: Int = #line, _ body: () throws -> R) {
    __r4Expectations += 1
    do { _ = try body() } catch { __r4Fail("expected no error but got \(error)", line) }
}

func __r4RunTest(_ name: String, _ body: () throws -> Void) {
    __r4CurrentTest = name
    __r4TestsRun += 1
    do { try body() } catch is __R4RequireFailure {} catch { __r4Fail("test threw \(error)", 0) }
}

func __r4Finish(expectedTests: Int) {
    print("R4EXM_SUMMARY tests_run=\(__r4TestsRun) tests_expected=\(expectedTests) expectations=\(__r4Expectations) failures=\(__r4Failures)")
    if __r4Failures != 0 || __r4TestsRun != expectedTests || __r4Expectations == 0 { exit(1) }
}
// ---- end shim ----
'''

ALLOWED_TEST_IMPORTS = {"Foundation"}
KNOWN_MACROS = {"expect", "require", "line", "file", "filePath", "fileID", "function", "column", "dsohandle",
                "selector", "keyPath"}
RUNALL_TRAIT = re.compile(r"^\.enabled\(\s*if\s*:\s*RUNALL\s*\)$")
SUMMARY_RE = re.compile(r"^R4EXM_SUMMARY tests_run=(\d+) tests_expected=(\d+) expectations=(\d+) failures=(\d+)$",
                        re.M)


@dataclass
class TestCase:
    suite: str  # "" for a free function
    func: str
    display: str
    throws: bool
    static: bool
    expectations: int


@dataclass
class Translation:
    ok: bool
    harness: str = ""
    tests: list[TestCase] = field(default_factory=list)
    diagnostics: list[str] = field(default_factory=list)
    suites: list[str] = field(default_factory=list)
    imports_dropped: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def n_tests(self) -> int:
        return len(self.tests)

    @property
    def n_expectations(self) -> int:
        return sum(t.expectations for t in self.tests)


def _split_args(m: str, src: str) -> list[tuple[str, str]]:
    """Top-level comma split of an argument list: [(masked, original)]."""
    out, depth, s = [], 0, 0
    for k, c in enumerate(m):
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif c == "," and depth == 0:
            out.append((m[s:k].strip(), src[s:k].strip()))
            s = k + 1
    if m[s:].strip():
        out.append((m[s:].strip(), src[s:].strip()))
    return out


def _check_traits(args: str, what: str, diags: list[str], *, allow_runall: bool) -> str:
    """Display name of a `@Test`/`@Suite` argument list; any trait other than `.enabled(if: RUNALL)` fails closed."""
    display = ""
    if not args.strip():
        return display
    for k, (ma, oa) in enumerate(_split_args(mask_swift(args), args)):
        if k == 0 and oa.startswith('"'):
            display = oa.strip('"')
            continue
        if allow_runall and RUNALL_TRAIT.match(" ".join(oa.split())):
            continue
        diags.append(f"unsupported_trait:{what}:{' '.join(oa.split())[:80]}")
    return display


def _replace_code(src: str, m: str, pattern: re.Pattern, repl: str) -> tuple[str, int]:
    """Regex replace on positions found in masked code only."""
    out, last, count = [], 0, 0
    for mt in pattern.finditer(m):
        out.append(src[last:mt.start()])
        out.append(repl)
        last = mt.end()
        count += 1
    out.append(src[last:])
    return "".join(out), count


EXPECT_THROWS = re.compile(r"#expect\s*\(\s*throws\s*:\s*")
EXPECT = re.compile(r"#expect\s*\(")
REQUIRE = re.compile(r"#require\s*\(")
ISSUE = re.compile(r"\bIssue\s*\.\s*record\s*\(")
MACRO = re.compile(r"#([A-Za-z_]\w*)")


def _count_expectations(m: str) -> int:
    return len(EXPECT.findall(m)) + len(REQUIRE.findall(m))


def translate_tests(files: list[tuple[str, str]]) -> Translation:
    """Translate an Exercism swift-testing target (list of (filename, text)) into a standalone harness."""
    diags: list[str] = []
    tests: list[TestCase] = []
    suites: list[str] = []
    dropped: list[str] = []
    chunks: list[str] = []
    for fname, src in files:
        m = mask_swift(src)
        for mac in sorted({x for x in MACRO.findall(m)} - KNOWN_MACROS):
            diags.append(f"unsupported_macro:{fname}:#{mac}")
        if re.search(r"#if\b", m):
            diags.append(f"unsupported_conditional_compilation:{fname}")
        for bad in ("withKnownIssue", "confirmation", "XCTestCase", "XCTAssert", "@available"):
            if re.search(rf"{re.escape(bad)}\b", m):
                diags.append(f"unsupported_construct:{fname}:{bad}")
        edits: list[tuple[int, int, str]] = []  # (start, end, replacement) on the original text
        for d in decls(src, m):
            text = src[d.start:d.end]
            if d.kind == "import":
                mod = text.split()[-1]
                if "testable" in [a for a, _ in d.attrs] or mod == "Testing":
                    dropped.append(" ".join(text.split()))
                    edits.append((d.start, d.end, f"// [r4 dropped] {' '.join(text.split())}"))
                elif mod not in ALLOWED_TEST_IMPORTS:
                    diags.append(f"unsupported_import:{fname}:{mod}")
                continue
            attr_names = [a for a, _ in d.attrs]
            if d.kind == "func" and "Test" in attr_names:  # free test function
                tc = _test_case(src, m, d, "", diags, fname)
                if tc:
                    tests.append(tc)
                    edits.append(_strip_attr_edit(src, m, d, "Test"))
                continue
            if d.kind in ("struct", "class", "enum", "actor", "extension") and d.body:
                members = decls(src, m, d.body[0], d.body[1])
                member_tests = [x for x in members if "Test" in [a for a, _ in x.attrs]]
                is_suite = "Suite" in attr_names or bool(member_tests)
                if not is_suite:
                    if _has_test_attr(m[d.start:d.end]):
                        diags.append(f"unsupported_nested_suite:{fname}:{d.name}")
                    continue
                if d.kind in ("extension", "actor"):
                    diags.append(f"unsupported_suite_kind:{fname}:{d.kind} {d.name}")
                    continue
                for a, args in d.attrs:
                    if a == "Suite":
                        _check_traits(args, f"@Suite {d.name}", diags, allow_runall=False)
                    elif a not in ("MainActor",):
                        diags.append(f"unsupported_suite_attribute:{fname}:@{a}")
                    if a == "MainActor":
                        diags.append(f"unsupported_suite_attribute:{fname}:@MainActor")
                if "Suite" in attr_names:
                    edits.append(_strip_attr_edit(src, m, d, "Suite"))
                suites.append(d.name)
                if re.search(r"\binit\s*\([^)]*\)\s*(?:async|throws\s+async)", m[d.body[0]:d.body[1]]):
                    diags.append(f"unsupported_async_init:{fname}:{d.name}")
                for x in members:
                    xa = [a for a, _ in x.attrs]
                    if "Test" in xa:
                        tc = _test_case(src, m, x, d.name, diags, fname)
                        if tc:
                            tests.append(tc)
                            edits.append(_strip_attr_edit(src, m, x, "Test"))
                    elif x.kind in TYPE_KINDS and _has_test_attr(m[x.start:x.end]):
                        diags.append(f"unsupported_nested_suite:{fname}:{d.name}.{x.name}")
                    elif "Suite" in xa:
                        diags.append(f"unsupported_nested_suite:{fname}:{d.name}.{x.name}")
                continue
        out = src
        for s, e, r in sorted(edits, reverse=True):
            out = out[:s] + r + out[e:]
        om = mask_swift(out)
        out, _ = _replace_code(out, om, EXPECT_THROWS, "__r4ExpectThrows(")
        om = mask_swift(out)
        out, _ = _replace_code(out, om, EXPECT, "__r4Expect(")
        om = mask_swift(out)
        out, _ = _replace_code(out, om, REQUIRE, "__r4Require(")
        om = mask_swift(out)
        out, _ = _replace_code(out, om, ISSUE, "__r4IssueRecord(")
        leftover = re.findall(r"@Test\b|@Suite\b|#expect\b|#require\b", mask_swift(out))
        if leftover:
            diags.append(f"untranslated:{fname}:{sorted(set(leftover))}")
        chunks.append(f"// ---- {fname} (translated) ----\n{out.strip()}\n")
    if not tests and not diags:
        diags.append("no_tests_found")
    warnings = [f"upstream_test_without_expectation:{t.suite}.{t.func}" for t in tests if t.expectations == 0]
    seen = Counter((t.suite, t.func) for t in tests)
    for k, c in seen.items():
        if c > 1:
            diags.append(f"duplicate_test:{k[0]}.{k[1]}")
    if diags:
        return Translation(False, "", tests, sorted(set(diags)), suites, dropped, warnings)
    runner = ["// ---- r4 runner: every parsed @Test, in source order, a fresh suite instance per test ----"]
    for t in tests:
        label = f"{t.suite}.{t.func}" if t.suite else t.func
        if not t.suite:
            call = f"try {t.func}()"
        elif t.static:
            call = f"try {t.suite}.{t.func}()"
        else:
            call = f"var __s = try {t.suite}(); try __s.{t.func}(); _ = __s"
        runner.append(f'__r4RunTest("{label}") {{ {call} }}')
    runner.append(f"__r4Finish(expectedTests: {len(tests)})")
    harness = "import Foundation\n\n" + SHIM + "\n" + "\n".join(chunks) + "\n" + "\n".join(runner) + "\n"
    return Translation(True, harness, tests, [], suites, dropped, warnings)


def _has_test_attr(m: str) -> bool:
    return bool(re.search(r"@Test\b|@Suite\b", m))


def _strip_attr_edit(src: str, m: str, d: Decl, attr: str) -> tuple[int, int, str]:
    """Edit that removes the `@attr(...)` attribute of a declaration (keeps everything else)."""
    k = m.find("@" + attr, d.start, d.end)
    j = k + 1 + len(attr)
    while j < d.end and m[j] in " \t":
        j += 1
    if j < d.end and m[j] == "(":
        j = _match_close(m, j, "(", ")") + 1
    return (k, j, "")


def _test_case(src: str, m: str, d: Decl, suite: str, diags: list[str], fname: str) -> TestCase | None:
    args = next(a for n, a in d.attrs if n == "Test")
    display = _check_traits(args, f"@Test {suite}.{d.name}", diags, allow_runall=True)
    if any(a not in ("Test",) for a, _ in d.attrs):
        diags.append(f"unsupported_test_attribute:{fname}:{suite}.{d.name}:{[a for a, _ in d.attrs]}")
    if d.kind != "func":
        diags.append(f"unsupported_test_kind:{fname}:{d.kind}")
        return None
    header = m[d.start:d.header_end]
    pm = re.search(rf"func\s+{re.escape(d.name)}\s*(<[^>]*>)?\s*\(", header)
    if not pm or pm.group(1):
        diags.append(f"unsupported_generic_test:{fname}:{suite}.{d.name}")
        return None
    po = header.find("(", pm.start())
    pc = _match_close(header, po, "(", ")")
    if header[po + 1:pc].strip():
        diags.append(f"unsupported_parameterized_test:{fname}:{suite}.{d.name}")
    effects = header[pc + 1:]
    if re.search(r"\basync\b", effects):
        diags.append(f"unsupported_async_test:{fname}:{suite}.{d.name}")
    if re.search(r"->", effects):
        diags.append(f"unsupported_test_return:{fname}:{suite}.{d.name}")
    if d.body is None:
        diags.append(f"test_without_body:{fname}:{suite}.{d.name}")
        return None
    return TestCase(suite, d.name, display, bool(re.search(r"\bthrows\b", effects)), "static" in d.modifiers,
                    _count_expectations(m[d.body[0]:d.body[1]]))


def summary_counts(stdout: str) -> dict | None:
    hits = SUMMARY_RE.findall(stdout)
    if len(hits) != 1:
        return None
    run, exp, ex, fails = map(int, hits[0])
    return {"tests_run": run, "tests_expected": exp, "expectations": ex, "failures": fails}


# ---------------------------------------------------------------- exercise model

@dataclass
class Exercise:
    slug: str
    kind: str  # concept | practice
    path: Path
    meta: dict
    cfg: dict  # config.json entry
    stub_files: list[tuple[str, str]]
    editor_files: list[tuple[str, str]]
    ref_files: list[tuple[str, str]]
    test_files: list[tuple[str, str]]
    instructions: str


def _read_files(base: Path, rels: Iterable[str]) -> list[tuple[str, str]]:
    out = []
    for r in rels:
        p = base / r
        if p.is_file():
            out.append((r, p.read_text(encoding="utf-8")))
    return out


def load_exercises(root: Path = SNAPSHOT) -> list[Exercise]:
    cfg = json.loads((root / "config.json").read_text())
    out = []
    for kind in ("concept", "practice"):
        for e in cfg["exercises"][kind]:
            d = root / "exercises" / kind / e["slug"]
            mp = d / ".meta/config.json"
            meta = json.loads(mp.read_text()) if mp.is_file() else {}
            files = meta.get("files", {})
            refs = files.get("exemplar") or files.get("example") or []
            tdirs = sorted({str(Path(t).parent) for t in files.get("test", [])})
            tests = []
            for td in tdirs:  # every Swift file of the test target, main file first
                main = [t for t in files.get("test", []) if str(Path(t).parent) == td]
                rest = sorted(str(p.relative_to(d)) for p in (d / td).glob("*.swift")
                              if str(p.relative_to(d)) not in main)
                tests += _read_files(d, main + rest)
            instr = ""
            for name in ("instructions.md", "instructions.append.md"):
                p = d / ".docs" / name
                if p.is_file():
                    instr += p.read_text(encoding="utf-8").strip() + "\n\n"
            out.append(Exercise(e["slug"], kind, d, meta, e, _read_files(d, files.get("solution", [])),
                                _read_files(d, files.get("editor", [])), _read_files(d, refs), tests,
                                instr.strip()))
    return out


# ---------------------------------------------------------------- context split and classification

def _file_decls(text: str) -> list[tuple[Decl, str]]:
    m = mask_swift(text)
    return [(d, text[d.start:d.end]) for d in decls(text, m)]


def _inherits(text: str, m: str, d: Decl) -> str:
    hdr = m[d.start:d.header_end]
    km = re.search(rf"\b{re.escape(d.kind)}\s+{re.escape(d.name)}\s*(<[^>]*>)?\s*:(.*)$", hdr, re.S)
    return km.group(2) if km else ""


def is_data_only(text: str, d: Decl, m: str) -> str:
    """Reason a reference declaration is data-only supplied context, or ""."""
    if d.kind == "protocol":
        return "protocol"
    if d.kind == "typealias":
        return "typealias"
    if d.kind not in ("enum", "struct") or d.body is None:
        return ""
    inh = _inherits(text, m, d)
    members = decls(text, m, d.body[0], d.body[1])
    if d.kind == "enum" and re.search(r"\bError\b", inh):
        if all(x.kind in ("case",) or (x.kind in ("var",) and "description" in x.name) for x in members):
            return "error_enum"
        return ""
    if d.kind == "enum":
        return "case_only_enum" if members and all(x.kind == "case" for x in members) else ""
    # struct: stored properties with explicit types only (no accessors, methods or initialisers)
    if members and all(x.kind in ("let", "var") and x.body is None and ":" in m[x.start:x.end]
                       and "=" not in m[x.start:x.end] for x in members):
        return "stored_struct"
    return ""


@dataclass
class Split:
    context: str
    solution: str
    entrypoint: str
    context_decls: list[str]
    context_origin: str  # editor | stub | reference | ""
    primary_decls: list[str]
    imports: list[str]


def _skeleton(text: str, m: str, d: Decl, indent: str = "") -> list[str]:
    """API skeleton of one declaration: header plus non-private member signatures, bodies removed."""
    if "private" in d.modifiers or "fileprivate" in d.modifiers:
        return []
    hdr = " ".join(text[d.start:d.header_end].split())
    if d.kind in TYPE_KINDS and d.body:
        lines = [f"{indent}{hdr} {{"]
        for x in decls(text, m, d.body[0], d.body[1]):
            lines += _skeleton(text, m, x, indent + "    ")
        lines.append(f"{indent}}}")
        return lines
    if d.kind in ("func", "init", "subscript"):
        return [f"{indent}{hdr}"]
    if d.kind in ("var", "let"):
        if d.body is not None:
            acc = m[d.body[0]:d.body[1]]
            access = "get set" if re.search(r"\bset\b", acc) else "get"
            return [f"{indent}{hdr} {{ {access} }}"] if not re.search(r"\b(?:didSet|willSet)\b", acc) \
                else [f"{indent}{hdr}"]
        whole = " ".join(text[d.start:d.end].split())
        if "=" in m[d.start:d.end] and re.search(r":\s*[^=]+=", " ".join(m[d.start:d.end].split())):
            return [f"{indent}{whole.split('=')[0].strip()}"]
        return [f"{indent}{whole}"]
    if d.kind in ("case", "typealias", "associatedtype"):
        return [f"{indent}{' '.join(text[d.start:d.end].split())}"]
    return []


def split_context(ex: Exercise) -> Split:
    """Context = editor files + stub declarations reused verbatim + data-only reference declarations.
    Solution = the remaining reference declarations, verbatim. Entry point = API skeleton of the solution."""
    imports: list[str] = []
    ctx_parts: list[str] = []
    ctx_names: list[str] = []
    origin = ""
    editor_norm: set[str] = set()
    for _, t in ex.editor_files:
        body = []
        for d, txt in _file_decls(t):
            if d.kind == "import":
                imports.append(" ".join(txt.split()))
                continue
            body.append(txt.strip())
            ctx_names.append(f"{d.kind} {d.name}")
            editor_norm.add(norm_decl_text(txt))
        if body:
            ctx_parts.append("\n\n".join(body))
            origin = "editor"
    stub_norm = {norm_decl_text(txt) for _, t in ex.stub_files for d, txt in _file_decls(t)
                 if d.kind not in ("import", "stmt")}
    sol_parts: list[str] = []
    primary: list[str] = []
    skel: list[str] = []
    data_ctx: list[str] = []
    for _, t in ex.ref_files:
        m = mask_swift(t)
        for d in decls(t, m):
            txt = t[d.start:d.end]
            nt = norm_decl_text(txt)
            if d.kind == "import":
                imports.append(" ".join(txt.split()))
                continue
            if nt in editor_norm:
                continue  # the reference ships its own copy of an editor file
            if nt in stub_norm and d.kind != "func" and _complete_in_stub(nt):
                ctx_parts.append(txt.strip())
                ctx_names.append(f"{d.kind} {d.name}")
                origin = origin or "stub"
                continue
            why = is_data_only(t, d, m)
            if why:
                data_ctx.append(txt.strip())
                ctx_names.append(f"{d.kind} {d.name} ({why})")
                continue
            sol_parts.append(txt.strip())
            primary.append(f"{d.kind} {d.name}")
            skel += _skeleton(t, m, d) + [""]
    if data_ctx and not origin:
        origin = "reference"
    ctx_parts += data_ctx
    imports = sorted(set(imports))
    solution = "\n\n".join(([*imports, ""] if imports else []) + sol_parts).strip() + "\n"
    return Split("\n\n".join(ctx_parts).strip(), solution, "\n".join(skel).strip(), ctx_names, origin, primary,
                 imports)


def _complete_in_stub(nt: str) -> bool:
    """A stub declaration reused verbatim by the reference is complete when it has no empty function body."""
    return not re.search(r"\)\s*(?:throws\s*)?(?:->\s*[^{]+)?\{\s*\}", nt)


FOUNDATION_RE = re.compile(r"\b(?:Codable|Encodable|Decodable|JSONEncoder|JSONDecoder|Date|DateFormatter|Calendar|"
                           r"DateComponents|TimeInterval|NumberFormatter|CharacterSet|NSRegularExpression|Data|"
                           r"components\(separatedBy|trimmingCharacters|String\(format)\b")
TOPIC_RULES = {
    "foundation_codable": ({"dates", "time", "importing"}, FOUNDATION_RE),
    "errors_optionals": ({"optional_values", "exception_handling", "optionals", "error-handling"},
                         re.compile(r"\bthrows\b|\bthrow\b|:\s*Error\b|\w\?(?:\s|$|[,)\]>])|\?\?|\bguard let\b|"
                                    r"\bif let\b")),
    "value_semantics": ({"records", "structural_equality", "discriminated_unions", "enumerations",
                         "stored-properties", "structs-and-classes", "value-and-reference-types", "inout-parameters"},
                        re.compile(r"\bstruct\b|\bmutating\b|\binout\b|\bEquatable\b|\bHashable\b|\benum\b")),
    "collections": ({"lists", "maps", "sets", "arrays", "matrices", "sequences", "dictionaries", "ranges",
                     "data_structures"},
                    re.compile(r"\bDictionary\b|\bSet<|\[\w+\s*:\s*\[?\w+\]?\]|\[\[|\.map\b|\.filter\b|\.reduce\b|"
                               r"\.sorted\b|\.zip\b|\bzip\(")),
    "protocols_generics": ({"generics", "protocols", "higher-order-functions"},
                           re.compile(r"\bprotocol\b|\bassociatedtype\b|\bsome\s+\w|\bwhere\s+\w+\s*:|"
                                      r"(?:func|struct|class|enum|extension)\s+\w+\s*<\s*\w+")),
    "concurrency": ({"concurrency", "async"}, re.compile(r"\basync\b|\bawait\b|\bactor\b|\bSendable\b|\bTask\s*\{")),
}


def topics_of(ex: Exercise, split: Split) -> list[str]:
    cfg_topics = set(ex.cfg.get("topics") or []) | set(ex.cfg.get("concepts") or [])
    code = mask_swift(split.context + "\n" + split.solution)
    out = [t for t, (names, rx) in TOPIC_RULES.items() if cfg_topics & names or rx.search(code)]
    n_types = sum(1 for _, t in ex.ref_files + ex.editor_files for d, _ in _file_decls(t)
                  if d.kind in ("struct", "class", "enum", "protocol", "actor"))
    if n_types >= 2:
        out.append("multi_type")
    return out


EXTERNAL_IMPORT_RE = re.compile(r"^\s*import\s+(?!Foundation\b|Testing\b)(\w+)", re.M)


def classify(ex: Exercise) -> dict:
    """Static audit entry for one exercise: class, reasons, topics, translation summary."""
    reasons: list[str] = []
    status = ex.cfg.get("status", "active")
    if status == "deprecated":
        reasons.append("deprecated_upstream")
    if not ex.ref_files:
        reasons.append("missing_reference")
    if not ex.test_files:
        reasons.append("missing_tests")
    for f, t in ex.ref_files + ex.editor_files + ex.test_files:
        for mod in EXTERNAL_IMPORT_RE.findall(strip_comments(t)):
            if mod == "XCTest":
                reasons.append("xctest_framework")
            else:
                reasons.append(f"external_dependency:{mod}")
    for f, t in ex.ref_files + ex.editor_files:
        if re.search(r"\b(?:UIKit|AppKit|SwiftUI|Combine|CoreData|Darwin)\b", mask_swift(t)):
            reasons.append("apple_only_api")
    tr = translate_tests(ex.test_files) if ex.test_files and "xctest_framework" not in reasons else None
    if tr is not None and not tr.ok:
        reasons += [f"unsupported_test_syntax:{d}" for d in tr.diagnostics]
    split = split_context(ex) if ex.ref_files else None
    if split is not None and not split.solution.strip("\n").strip() or (split and not split.primary_decls):
        reasons.append("empty_solution_after_split")
    reasons = sorted(set(reasons))
    if reasons:
        cls = "unsuitable"
    elif split.context_origin in ("editor", "stub"):
        cls = "native_context"
    elif split.context_origin == "reference":
        cls = "splittable_context"
    else:
        cls = "algo_unit"
    return {
        "slug": ex.slug, "kind": ex.kind, "status": status, "difficulty": ex.cfg.get("difficulty"),
        "class": cls, "unsuitable_reasons": reasons,
        "config_topics": sorted(set(ex.cfg.get("topics") or []) | set(ex.cfg.get("concepts") or [])),
        "target_topics": topics_of(ex, split) if split else [],
        "context_decls": split.context_decls if split else [], "context_origin": split.context_origin if split else "",
        "primary_decls": split.primary_decls if split else [],
        "tests_parsed": tr.n_tests if tr else 0, "expectations_parsed": tr.n_expectations if tr else 0,
        "translation_ok": bool(tr and tr.ok), "translation_warnings": tr.warnings if tr else [],
        "files": {"reference": [f for f, _ in ex.ref_files], "editor": [f for f, _ in ex.editor_files],
                  "stub": [f for f, _ in ex.stub_files], "tests": [f for f, _ in ex.test_files]},
        "content_sha256": sha256_text(json.dumps([ex.ref_files, ex.editor_files, ex.stub_files, ex.test_files,
                                                  ex.instructions])),
    }


# ---------------------------------------------------------------- families

FAMILY_SEEDS = (  # slug prefixes that name one upstream problem family
    "resistor-color", "lasagna",
)
FAMILY_GROUPS = (  # explicit upstream problem families with different slugs
    ("binary", "hexadecimal", "octal", "trinary"),  # one base-conversion problem per base
)
SIM_FAMILY = 0.35  # reference 5-gram containment that joins two exercises on its own
SIM_FAMILY_NAMED = 0.25  # containment that joins two exercises sharing one distinctive declaration name


def _grams(text: str, n: int = 5) -> set[tuple[str, ...]]:
    w = re.findall(r"[A-Za-z_]\w*|\d+", mask_swift(text))
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def families(exs: list[Exercise]) -> dict[str, dict]:
    """Union-find over: a shared slug family prefix or explicit group; two or more shared declaration names, or one
    shared name with reference 5-gram containment >= SIM_FAMILY_NAMED; or containment >= SIM_FAMILY alone.
    Family id = `fam_exm_` + sha256 of the sorted member slugs."""
    parent = {e.slug: e.slug for e in exs}
    why: dict[str, list[str]] = defaultdict(list)

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str, reason: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
        why[a].append(f"{reason}:{b}")
        why[b].append(f"{reason}:{a}")

    for p in FAMILY_SEEDS:
        members = sorted(e.slug for e in exs if e.slug == p or e.slug.startswith(p + "-"))
        for s in members[1:]:
            union(members[0], s, "slug_prefix")
    present = {e.slug for e in exs}
    for grp in FAMILY_GROUPS:
        members = sorted(present & set(grp))
        for s in members[1:]:
            union(members[0], s, "explicit_group")
    names: dict[str, set[str]] = {}
    grams: dict[str, set] = {}
    for e in exs:
        ns = set()
        for _, t in e.ref_files + e.editor_files:
            for d, _ in _file_decls(t):
                if d.kind in ("struct", "class", "enum", "protocol", "actor", "func") and len(d.name) >= 5:
                    ns.add(d.name)
        names[e.slug] = ns
        grams[e.slug] = set().union(*[_grams(t) for _, t in e.ref_files]) if e.ref_files else set()
    slugs = sorted(names)
    for i, a in enumerate(slugs):
        for b in slugs[i + 1:]:
            shared = names[a] & names[b]
            ga, gb = grams[a], grams[b]
            c = len(ga & gb) / min(len(ga), len(gb)) if ga and gb else 0.0
            if len(shared) >= 2 or (shared and c >= SIM_FAMILY_NAMED):
                union(a, b, f"shared_names[{','.join(sorted(shared))}]")
            if c >= SIM_FAMILY:
                union(a, b, f"ref_5gram_containment={c:.2f}")
    groups: dict[str, list[str]] = defaultdict(list)
    for s in slugs:
        groups[find(s)].append(s)
    out = {}
    for members in groups.values():
        fid = "fam_exm_" + sha256_text("|".join(sorted(members)))[:16]
        for s in members:
            out[s] = {"family_id": fid, "members": sorted(members), "links": sorted(set(why[s]))}
    return out


# ---------------------------------------------------------------- records

def build_prompt(ex: Exercise, split: Split) -> str:
    from eval.benchmarks import SWIFTEVAL_CONTEXT_BLOCK, SWIFTEVAL_USER_TEMPLATE
    ctx = SWIFTEVAL_CONTEXT_BLOCK.format(context=split.context) if split.context else ""
    return SWIFTEVAL_USER_TEMPLATE.format(query=ex.instructions, context_block=ctx, entrypoint=split.entrypoint)


def build_records(ex: Exercise, split: Split, tr: Translation, family_id: str, track: str) -> tuple[dict, dict]:
    """One SFT row and one RL row in the Round 4 shape, hard-tagged train_only and never holdout eligible."""
    rid = f"r4_exm_{ex.slug}"
    common = {
        "id": rid, "family_id": family_id, "source": SOURCE, "source_commit": PINNED_COMMIT, "license": LICENSE,
        "source_path": str(ex.path.relative_to(ex.path.parents[2])), "track": track,
        "train_only": True, "holdout_eligible": False, "adapter_version": ADAPTER_VERSION,
        "system": SYSTEM_PROMPT, "user": build_prompt(ex, split), "context": split.context, "tests": tr.harness,
    }
    sft = {**common, "assistant": f"```swift\n{split.solution.strip()}\n```"}
    rl = {**common, "kind": "unit_assert", "pass_marker": "per_job_secret_v2", "tests_parsed": tr.n_tests}
    assert_tags(sft)
    assert_tags(rl)
    return sft, rl


def assert_tags(row: dict) -> None:
    if not (row.get("train_only") is True and row.get("holdout_eligible") is False and row.get("source") == SOURCE
            and row.get("source_commit") == PINNED_COMMIT and row.get("license") == LICENSE):
        raise SystemExit(f"train_only tag invariant broken for {row.get('id')}, stop")


# ---------------------------------------------------------------- selection

def select_sample(catalog: list[dict], fams: dict[str, dict], k: int = SAMPLE_SIZE) -> list[dict]:
    """Up to k context candidates, one per family: most target topics first, then native before splittable,
    then ascending sha256(SAMPLE_SALT|slug)."""
    cands = [c for c in catalog if c["class"] in ("native_context", "splittable_context")]

    def key(c: dict) -> tuple:
        return (-len(c["target_topics"]), 0 if c["class"] == "native_context" else 1,
                sha256_text(f"{SAMPLE_SALT}|{c['slug']}"))

    out, used = [], set()
    for c in sorted(cands, key=key):
        f = fams[c["slug"]]["family_id"]
        if f in used:
            continue
        used.add(f)
        out.append({"slug": c["slug"], "class": c["class"], "family_id": f, "target_topics": c["target_topics"],
                    "rank_sha256": sha256_text(f"{SAMPLE_SALT}|{c['slug']}")})
        if len(out) == k:
            break
    return out


# ---------------------------------------------------------------- negative-control stubs

def fatal_body_stub(solution: str) -> str:
    """The reference solution with every outermost func/init/subscript body replaced by `fatalError`.
    A harness that still passes this never exercised the solution."""
    m = mask_swift(solution)
    edits: list[tuple[int, int]] = []

    def walk(start: int, end: int) -> None:
        for d in decls(solution, m, start, end):
            if d.kind in ("func", "init", "subscript") and d.body:
                edits.append(d.body)
            elif d.kind in TYPE_KINDS and d.body:
                walk(*d.body)

    walk(0, len(solution))
    out = solution
    for s, e in sorted(edits, reverse=True):
        out = out[:s] + ' fatalError("r4-negative-control") ' + out[e:]
    return out


def starter_program(ex: Exercise) -> str:
    """What a student starts from: editor files plus the stub solution files, verbatim."""
    return "\n\n".join(t for _, t in ex.editor_files + ex.stub_files)


# ---------------------------------------------------------------- Docker execution

@dataclass
class RunOutcome:
    compiled: bool
    status: str
    passed: bool
    counts: dict | None
    diag: str


def run_program(pool, image: str, context: str, solution: str, harness: str, run_timeout_s: int) -> RunOutcome:
    """Compile with the shared pool and run once in a fresh disposable container (`eval/sandbox.py`)."""
    from eval.benchmarks import marker_passed, new_pass_marker, redact_markers
    from eval.sandbox import cleanup_job, run_binary
    from scripts.colab_phase1_data import assemble_unit_test_swift
    marker = new_pass_marker("__SWIFT_UNIT_PASS")
    src = assemble_unit_test_swift(solution, harness, context=context, marker=marker)
    cr = pool.compile(src)
    try:
        if not cr.ok:
            return RunOutcome(False, "compile_error" if not cr.timed_out else "compile_timeout", False, None,
                              redact_markers(cr.stderr[-1500:], marker))
        rr = run_binary(cr.job_dir, image=image, run_timeout_s=run_timeout_s)
        passed = rr.status == "ok" and marker_passed(rr.stdout, marker)
        tail = "\n".join(rr.stdout.splitlines()[-6:])
        return RunOutcome(True, rr.status, passed, summary_counts(rr.stdout),
                          redact_markers((tail + "\n" + rr.stderr[-600:]).strip(), marker))
    finally:
        cleanup_job(cr.job_dir)


def docker_sample(exs: dict[str, Exercise], sample: list[dict], *, workers: int = 4, run_timeout_s: int = 20,
                  compile_timeout_s: int = 180) -> list[dict]:
    from concurrent.futures import ThreadPoolExecutor
    from eval.sandbox import CompilePool
    jobs = []
    for s in sample:
        ex = exs[s["slug"]]
        split, tr = split_context(ex), translate_tests(ex.test_files)
        jobs += [(s["slug"], "positive_1", split.context, split.solution, tr.harness),
                 (s["slug"], "positive_2", split.context, split.solution, tr.harness),
                 (s["slug"], "negative_starter_stub", "", starter_program(ex), tr.harness),
                 (s["slug"], "negative_fatal_bodies", split.context, fatal_body_stub(split.solution), tr.harness)]
    results: dict[tuple[str, str], RunOutcome] = {}
    with CompilePool(workers=workers, compile_timeout_s=compile_timeout_s) as pool:
        def go(j):
            return (j[0], j[1]), run_program(pool, pool.image, j[2], j[3], j[4], run_timeout_s)
        with ThreadPoolExecutor(max_workers=workers) as tp:
            for key, res in tp.map(go, jobs):
                results[key] = res
                print(f"  {key[0]:<24} {key[1]:<22} {res.status:<14} passed={res.passed}", file=sys.stderr)
    out = []
    for s in sample:
        ex = exs[s["slug"]]
        tr = translate_tests(ex.test_files)
        runs = {kind: results[(s["slug"], kind)] for kind in
                ("positive_1", "positive_2", "negative_starter_stub", "negative_fatal_bodies")}
        pos = [runs["positive_1"], runs["positive_2"]]
        parity = all(r.counts and r.counts["tests_run"] == tr.n_tests == r.counts["tests_expected"]
                     and r.counts["failures"] == 0 for r in pos)
        out.append({
            "slug": s["slug"], "tests_parsed": tr.n_tests, "expectations_parsed": tr.n_expectations,
            "positive_pass_2x": all(r.passed for r in pos), "parity_tests_run_equals_parsed": parity,
            "expectations_run": [r.counts["expectations"] if r.counts else None for r in pos],
            "negative_starter_stub_failed": not runs["negative_starter_stub"].passed,
            "negative_fatal_bodies_failed": not runs["negative_fatal_bodies"].passed,
            "runs": {k: {"compiled": r.compiled, "status": r.status, "passed": r.passed, "counts": r.counts,
                         "diag": r.diag if (not r.passed and k.startswith("positive")) or
                         (r.passed and k.startswith("negative")) else ""}
                     for k, r in runs.items()},
            "negative_failure_modes": {k: r.status for k, r in runs.items() if k.startswith("negative")},
        })
    return out


# ---------------------------------------------------------------- detector v2 and overlap

def detector_screen(rows: list[dict], split: str = "sft_train") -> dict:
    """All screening layers of `round4_overlap_screen.classify_record` with the frozen detector v2 preparation."""
    from data_gen import round4_detector_v2 as D
    from data_gen import round4_overlap_screen as scr
    from data_gen.round4_v3_exposure_audit import normalize_export_row
    pins = D.verify_pins()
    prep, spec = D.load_frozen_prep()
    deny = scr.build_denylist(scr.load_adjudication(), scr.load_reviews())
    out = []
    for i, row in enumerate(rows):
        ck = normalize_export_row(row, split=split, row_index=i)["content_key"]
        res = scr.classify_record(scr.r4_content(row), ck, row["family_id"], deny, {}, prep)
        out.append({"id": row["id"], "family_id": row["family_id"], "content_key": ck,
                    "restriction": res["restriction"], "reasons": res["reasons"],
                    "blocking": {t: v["tier"] for t, v in D.blocking(res["hits"]).items()},
                    "hits": res["hits"]})
    return {"detector": {"version": D.DETECTOR_VERSION, "spec_sha256": spec["spec_sha256"]}, "pins": pins,
            "rows": out, "restrictions": dict(Counter(r["restriction"] for r in out)), "clearance_granted": False}


def heldout_dedup_screen(rows: list[dict]) -> dict:
    """The repository's original held-out screen (`data_gen.dedup.HeldOutDedup`, fails closed on missing eval
    files) on prompt, solution, context and tests. Independent of detector v2; never a substitute for it."""
    from data_gen.dedup import HeldOutDedup
    dd = HeldOutDedup()
    out = []
    for r in rows:
        hit, why = dd.check(r["user"], r.get("assistant", ""), context=r["context"], tests=r["tests"])
        out.append({"id": r["id"], "contaminated": hit, "reason": why})
    return {"eval_sources_sha256": dd.source_hashes, "eval_source_counts": dd.source_counts, "rows": out,
            "contaminated": sum(r["contaminated"] for r in out)}


def _code_grams(text: str, n: int = 6) -> set[tuple[str, ...]]:
    from data_gen.dedup import _ngrams, _norm_words, extract_all_fenced_or_raw, strip_swift_comments
    return _ngrams(_norm_words(strip_swift_comments(extract_all_fenced_or_raw(text))), n, lexical_only=True)


def training_overlap(rows: list[dict], threshold: float = 0.5) -> dict:
    """Near-duplicate check of each sampled solution against v3 training rows and Round 4 rows (6-gram
    containment of the sample's code) plus exact content-key equality. Overlap here is intra-training duplication,
    reported, not leakage into evaluation."""
    from data_gen import round4_overlap_screen as scr
    from data_gen.round4_training_decision import validate_training_supply_decision
    from data_gen.round4_v3_exposure_audit import normalize_export_row
    v3, _ = scr.load_rows()
    prev = validate_training_supply_decision(check_overlaps=False)
    corpus = [("v3", f"{r['split']}:{r['row_index']}", r["content_key"],
               "\n".join(str(r["row"].get(k) or "") for k in ("assistant", "solution", "code", "context")))
              for r in v3]
    for i, r in enumerate(prev["all_sft_rows"]):
        ck = normalize_export_row(r, split="sft_train", row_index=i)["content_key"]
        corpus.append(("round4", r["id"], ck, f"{r.get('assistant', '')}\n{r.get('context', '')}"))
    cg = [(src, rid, ck, _code_grams(t)) for src, rid, ck, t in corpus]
    keys = {ck: (src, rid) for src, rid, ck, _ in cg}
    out = []
    for i, row in enumerate(rows):
        ck = normalize_export_row(row, split="sft_train", row_index=i)["content_key"]
        g = _code_grams(row["assistant"] + "\n" + row["context"])
        best = (0.0, "", "")
        for src, rid, _, h in cg:
            if g and h:
                c = len(g & h) / len(g)
                if c > best[0]:
                    best = (c, src, rid)
        out.append({"id": row["id"], "exact_content_key_match": keys.get(ck), "max_containment": round(best[0], 4),
                    "max_source": best[1], "max_row": best[2], "flagged": best[0] >= threshold})
    return {"threshold": threshold, "corpus_rows": {"v3": len(v3), "round4": len(prev["all_sft_rows"])},
            "rows": out, "flagged": sum(r["flagged"] for r in out)}


# ---------------------------------------------------------------- tokens

def token_budget(rows: list[dict], tokenizer_dir: Path = TOKENIZER_DIR, max_len: int = MAX_SEQ_LEN) -> dict:
    """Exact total and supervised (assistant) tokens with the pinned local tokenizer and chat template."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True)
    per = []
    for r in rows:
        msgs = [{"role": "system", "content": r["system"]}, {"role": "user", "content": r["user"]}]
        kw = {"tokenize": False}
        try:
            prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False, **kw)
            full = tok.apply_chat_template(msgs + [{"role": "assistant", "content": r["assistant"]}],
                                           enable_thinking=False, **kw)
        except TypeError:
            prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, **kw)
            full = tok.apply_chat_template(msgs + [{"role": "assistant", "content": r["assistant"]}], **kw)
        n_prompt = len(tok(prompt, add_special_tokens=False)["input_ids"])
        n_full = len(tok(full, add_special_tokens=False)["input_ids"])
        per.append({"id": r["id"], "prompt_tokens": n_prompt, "total_tokens": n_full,
                    "supervised_tokens": n_full - n_prompt, "fits_max_seq_len": n_full <= max_len})
    fit = [p for p in per if p["fits_max_seq_len"]]
    return {"tokenizer": str(tokenizer_dir.relative_to(ROOT)) if tokenizer_dir.is_relative_to(ROOT) else str(tokenizer_dir),
            "tokenizer_json_sha256": sha256_bytes((tokenizer_dir / "tokenizer.json").read_bytes()),
            "max_seq_len": max_len, "rows": per, "n": len(per), "n_fit": len(fit),
            "total_tokens": sum(p["total_tokens"] for p in per),
            "supervised_tokens": sum(p["supervised_tokens"] for p in per),
            "total_tokens_fit": sum(p["total_tokens"] for p in fit),
            "supervised_tokens_fit": sum(p["supervised_tokens"] for p in fit)}


# ---------------------------------------------------------------- pipeline

def build_catalog(root: Path = SNAPSHOT, *, verify: bool = True) -> dict:
    pin = verify_snapshot(root) if verify else {"commit": "unverified-fixture"}
    exs = load_exercises(root)
    fams = families(exs)
    catalog = []
    for ex in exs:
        c = classify(ex)
        c["family_id"] = fams[ex.slug]["family_id"]
        c["family_members"] = fams[ex.slug]["members"]
        catalog.append(c)
    sample = select_sample(catalog, fams)
    summary = {
        "exercises": len(catalog), "by_kind": dict(Counter(c["kind"] for c in catalog)),
        "by_class": dict(Counter(c["class"] for c in catalog)),
        "unsuitable_reasons": dict(Counter(r.split(":")[0] + (":" + r.split(":")[1] if r.startswith("external")
                                                              else "") for c in catalog
                                           for r in c["unsuitable_reasons"])),
        "families": len({c["family_id"] for c in catalog}),
        "multi_member_families": sorted({tuple(c["family_members"]) for c in catalog if len(c["family_members"]) > 1}),
        "translation_ok": sum(c["translation_ok"] for c in catalog),
        "tests_parsed_translatable": sum(c["tests_parsed"] for c in catalog if c["translation_ok"]),
        "target_topics_usable": dict(Counter(t for c in catalog if c["class"] != "unsuitable"
                                             for t in c["target_topics"])),
        "context_candidates": sum(c["class"] in ("native_context", "splittable_context") for c in catalog),
    }
    return {"adapter_version": ADAPTER_VERSION, "snapshot": pin, "summary": summary, "catalog": catalog,
            "sample": sample, "clearance_granted": False}


def sample_rows(root: Path, sample: list[dict]) -> tuple[list[dict], list[dict], dict[str, Exercise]]:
    exs = {e.slug: e for e in load_exercises(root)}
    sft, rl = [], []
    for s in sample:
        ex = exs[s["slug"]]
        split, tr = split_context(ex), translate_tests(ex.test_files)
        a, b = build_records(ex, split, tr, s["family_id"], "context_unit" if split.context else "algo_unit")
        sft.append(a)
        rl.append(b)
    return sft, rl, exs


def all_usable_rows(root: Path, catalog: list[dict]) -> list[dict]:
    """Unverified projection rows for every statically usable exercise (no Docker, never cleared)."""
    exs = {e.slug: e for e in load_exercises(root)}
    rows = []
    for c in catalog:
        if c["class"] == "unsuitable":
            continue
        ex = exs[c["slug"]]
        split, tr = split_context(ex), translate_tests(ex.test_files)
        rows.append(build_records(ex, split, tr, c["family_id"],
                                  "context_unit" if split.context else "algo_unit")[0])
    return rows


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def write_manifest(out_dir: Path) -> dict:
    files = sorted(p for p in out_dir.rglob("*") if p.is_file() and p.name != "sha256.json")
    man = {str(p.relative_to(out_dir)): sha256_bytes(p.read_bytes()) for p in files}
    write_json(out_dir / "sha256.json", man)
    return man


def cmd_catalog(out_dir: Path = OUT_DIR, root: Path = SNAPSHOT, *, verify: bool = True) -> dict:
    rep = build_catalog(root, verify=verify)
    write_json(out_dir / "catalog.json", rep)
    sft, rl, _ = sample_rows(root, rep["sample"])
    write_jsonl(out_dir / "sample_sft_train_only.jsonl", sft)
    write_jsonl(out_dir / "sample_rl_train_only.jsonl", rl)
    return rep


def _harness_digest(rows: list[dict]) -> str:
    return sha256_text(json.dumps([[r["id"], r["context"], r["assistant"], r["tests"]] for r in rows]))


def cmd_sample(out_dir: Path = OUT_DIR, root: Path = SNAPSHOT, *, workers: int = 4, reuse_docker: bool = False) -> dict:
    rep = cmd_catalog(out_dir, root)
    sft, rl, exs = sample_rows(root, rep["sample"])
    dpath = out_dir / "docker_results.json"
    prev = json.loads(dpath.read_text()) if dpath.is_file() else None
    if reuse_docker and prev and [r["slug"] for r in prev["results"]] == [s["slug"] for s in rep["sample"]] \
            and prev.get("harness_sha256") == _harness_digest(sft):
        dock = prev["results"]
        print("docker: reusing recorded results for the identical sample and harnesses", file=sys.stderr)
    else:
        print(f"docker: {len(rep['sample'])} exercises x 4 runs", file=sys.stderr)
        dock = docker_sample(exs, rep["sample"], workers=workers)
        write_json(dpath, {"image": _image(), "harness_sha256": _harness_digest(sft), "results": dock})
    print("detector v2…", file=sys.stderr)
    try:
        det = detector_screen(sft)
        usable = all_usable_rows(root, rep["catalog"])
        det_all = detector_screen(usable)
        write_json(out_dir / "detector_v2_screen_all_usable_unverified.json",
                   {k: v for k, v in det_all.items() if k != "rows"} |
                   {"rows": [{k: r[k] for k in ("id", "family_id", "restriction", "blocking", "reasons")}
                             for r in det_all["rows"]]})
    except SystemExit as e:  # fail closed: no row is screened, so none can survive
        det = {"status": "blocked", "reason": str(e), "rows": [], "clearance_granted": False}
        print(f"detector v2 blocked: {e}", file=sys.stderr)
    write_json(out_dir / "detector_v2_screen.json", det)
    print("held-out dedup…", file=sys.stderr)
    write_json(out_dir / "heldout_dedup_screen.json",
               {"sample": heldout_dedup_screen(sft),
                "all_usable_unverified": heldout_dedup_screen(all_usable_rows(root, rep["catalog"]))})
    print("training overlap…", file=sys.stderr)
    ov = training_overlap(sft)
    write_json(out_dir / "training_overlap.json", ov)
    return {"catalog": rep, "docker": dock, "detector": det, "overlap": ov}


def _image() -> str:
    from eval.sandbox import resolve_image
    return resolve_image()


def cmd_tokens(out_dir: Path = OUT_DIR, root: Path = SNAPSHOT) -> dict:
    rep = json.loads((out_dir / "catalog.json").read_text())
    verify_snapshot(root)
    sft, _, _ = sample_rows(root, rep["sample"])
    st = sample_status(out_dir, sft)
    prov = [r for r in sft if st[r["id"]]["provisional"]]
    cleared = [r for r in sft if st[r["id"]]["cleared"]]
    usable = all_usable_rows(root, rep["catalog"])
    tb = {"sample_all": token_budget(sft), "sample_provisional_detector_pending": token_budget(prov),
          "sample_cleared": token_budget(cleared) if cleared else {"n": 0, "total_tokens": 0, "supervised_tokens": 0},
          "projection_all_usable_unverified": {k: v for k, v in token_budget(usable).items() if k != "rows"},
          "status": st}
    write_json(out_dir / "token_budget.json", tb)
    return tb


def sample_status(out_dir: Path, rows: list[dict]) -> dict[str, dict]:
    """Per sampled row: Docker 2x pass with test-count parity, both negative controls failed, held-out dedup clean
    (`provisional`); `cleared` additionally needs a detector v2 screen with restriction `none`."""
    dock = {r["slug"]: r for r in json.loads((out_dir / "docker_results.json").read_text())["results"]}
    det_rep = json.loads((out_dir / "detector_v2_screen.json").read_text())
    det = {r["id"]: r for r in det_rep.get("rows", [])}
    ded = {r["id"]: r for r in json.loads((out_dir / "heldout_dedup_screen.json").read_text())["sample"]["rows"]}
    out = {}
    for row in rows:
        d = dock[row["id"].removeprefix("r4_exm_")]
        docker_ok = (d["positive_pass_2x"] and d["parity_tests_run_equals_parsed"]
                     and d["negative_starter_stub_failed"] and d["negative_fatal_bodies_failed"])
        dedup_ok = not ded[row["id"]]["contaminated"]
        det_state = det[row["id"]]["restriction"] if row["id"] in det else det_rep.get("status", "missing")
        out[row["id"]] = {"docker_ok": docker_ok, "heldout_dedup_ok": dedup_ok, "detector_v2": det_state,
                          "provisional": docker_ok and dedup_ok,
                          "cleared": docker_ok and dedup_ok and det_state == "none", "track": row["track"]}
    return out


# ---------------------------------------------------------------- full train_only ingestion (checkpoint 15)

FULL_OUT_DIR = ROOT / "data/synth/round4/checkpoint15_exercism_full"
INGEST_VERSION = "r4-exercism-ingest-v1"
CONTEXT_QUALITIES = ("algo_unit", "rich_context", "thin_error_enum_context")


def context_quality(split: Split) -> str:
    """`algo_unit` (no supplied context), `thin_error_enum_context` (the whole context is one error enum with
    cases only, whatever its origin) or `rich_context` (editor/stub files, structs, protocols, several decls)."""
    if not split.context.strip():
        return "algo_unit"
    m = mask_swift(split.context)
    ds = [d for d in decls(split.context, m) if d.kind not in ("import",)]
    if len(ds) == 1 and is_data_only(split.context, ds[0], m) == "error_enum":
        return "thin_error_enum_context"
    return "rich_context"


def ingest_rows(root: Path, catalog: list[dict]) -> tuple[list[dict], list[dict], dict[str, Exercise]]:
    """SFT and RL rows for every statically usable exercise, in catalog order, with ingest metadata."""
    exs = {e.slug: e for e in load_exercises(root)}
    sft, rl = [], []
    for c in catalog:
        if c["class"] == "unsuitable":
            continue
        ex = exs[c["slug"]]
        split, tr = split_context(ex), translate_tests(ex.test_files)
        a, b = build_records(ex, split, tr, c["family_id"], "context_unit" if split.context else "algo_unit")
        meta = {"context_quality": context_quality(split), "exercise_class": c["class"],
                "context_decls": list(split.context_decls), "ingest_version": INGEST_VERSION}
        sft.append({**a, **meta})
        rl.append({**b, **meta})
    for r in sft + rl:
        assert_tags(r)
    return sft, rl, exs


RESTRICTION_ORDER = ("none", "needs_review", "quarantined", "excluded")


def _worst(states: list[str]) -> str:
    """Most restrictive state; anything unknown (blocked, missing) outranks every known restriction."""
    unknown = sorted(s for s in states if s not in RESTRICTION_ORDER)
    return unknown[0] if unknown else max(states, key=RESTRICTION_ORDER.index)


def ingest_gates(sft: list[dict], dock: list[dict], det: dict, dedup: dict, tokens: dict) -> dict[str, dict]:
    """Per row: every gate and the final decision. `det` and `dedup` map a row kind ("sft", "rl") to its screen;
    the SFT row and the RL row of one exercise must both be clean. Fail closed: a missing screen or screen entry is
    a failure. Leakage gates (held-out dedup, detector v2) block the whole family; Docker or length failures drop
    only that row."""
    dk = {d["slug"]: d for d in dock}
    kinds = ("sft", "rl")
    dt = {k: {r["id"]: r for r in det.get(k, {}).get("rows", [])} for k in kinds}
    dd = {k: {r["id"]: r for r in dedup.get(k, {}).get("rows", [])} for k in kinds}
    tk = {r["id"]: r for r in tokens.get("rows", [])}
    out: dict[str, dict] = {}
    for r in sft:
        rid = r["id"]
        d = dk.get(rid.removeprefix("r4_exm_"))
        docker_ok = bool(d and d["positive_pass_2x"] and d["parity_tests_run_equals_parsed"]
                         and d["negative_starter_stub_failed"] and d["negative_fatal_bodies_failed"])
        dedup_by = {k: rid in dd[k] and dd[k][rid]["contaminated"] is False for k in kinds}
        det_by = {k: dt[k][rid]["restriction"] if rid in dt[k] else det.get(k, {}).get("status", "missing")
                  for k in kinds}
        det_state = _worst(list(det_by.values()))
        dedup_ok = all(dedup_by.values())
        fits = bool(tk.get(rid, {}).get("fits_max_seq_len"))
        out[rid] = {"family_id": r["family_id"], "context_quality": r["context_quality"], "docker_ok": docker_ok,
                    "heldout_dedup_ok": dedup_ok, "heldout_dedup_by_kind": dedup_by, "detector_v2": det_state,
                    "detector_v2_by_kind": det_by, "fits_max_seq_len": fits,
                    "leakage_ok": dedup_ok and det_state == "none"}
    blocked_fams = {g["family_id"] for g in out.values() if not g["leakage_ok"]}
    for rid, g in out.items():
        g["family_blocked"] = g["family_id"] in blocked_fams
        g["retained"] = g["docker_ok"] and g["leakage_ok"] and g["fits_max_seq_len"] and not g["family_blocked"]
        g["drop_reasons"] = [k for k, bad in (("docker", not g["docker_ok"]),
                                              ("heldout_dedup", not g["heldout_dedup_ok"]),
                                              ("detector_v2", g["detector_v2"] != "none"),
                                              ("max_seq_len", not g["fits_max_seq_len"]),
                                              ("family_blocked", g["family_blocked"] and g["leakage_ok"])) if bad]
    return out


def ingest_summary(gates: dict[str, dict], dock: list[dict]) -> dict:
    kept = [g for g in gates.values() if g["retained"]]

    def by_q(rows: list[dict]) -> dict:
        return {q: {"rows": sum(g["context_quality"] == q for g in rows),
                    "families": len({g["family_id"] for g in rows if g["context_quality"] == q})}
                for q in CONTEXT_QUALITIES}

    return {
        "usable_exercises": len(gates), "retained_rows": len(kept),
        "retained_families": len({g["family_id"] for g in kept}), "retained_by_context_quality": by_q(kept),
        "usable_by_context_quality": by_q(list(gates.values())),
        "drop_reasons": dict(Counter(r for g in gates.values() for r in g["drop_reasons"])),
        "detector_v2_restrictions": dict(Counter(g["detector_v2"] for g in gates.values())),
        "docker": {"positive_pass_2x": sum(d["positive_pass_2x"] for d in dock),
                   "parity": sum(d["parity_tests_run_equals_parsed"] for d in dock),
                   "negative_starter_stub_failed": sum(d["negative_starter_stub_failed"] for d in dock),
                   "negative_fatal_bodies_failed": sum(d["negative_fatal_bodies_failed"] for d in dock),
                   "tests_parsed": sum(d["tests_parsed"] for d in dock),
                   "positive_failure_status": dict(Counter(d["runs"]["positive_1"]["status"] for d in dock
                                                           if not d["positive_pass_2x"])),
                   "negative_failure_modes": dict(Counter(f"{k}:{v}" for d in dock
                                                          for k, v in d["negative_failure_modes"].items()))},
    }


def cmd_ingest(out_dir: Path = FULL_OUT_DIR, root: Path = SNAPSHOT, *, workers: int = 4,
               reuse_docker: bool = False, verify: bool = True) -> dict:
    """Full `train_only` ingestion: Docker 2x + controls, held-out dedup, detector v2 (fail closed), training
    overlap (reported), exact tokens; only rows passing every gate are emitted. Clearance is never granted for
    holdout use: every emitted row is `train_only=True, holdout_eligible=False`."""
    rep = build_catalog(root, verify=verify)
    sft, rl, exs = ingest_rows(root, rep["catalog"])
    dpath = out_dir / "docker_results.json"
    prev = json.loads(dpath.read_text()) if dpath.is_file() else None
    slugs = [r["id"].removeprefix("r4_exm_") for r in sft]
    if reuse_docker and prev and [r["slug"] for r in prev["results"]] == slugs \
            and prev.get("harness_sha256") == _harness_digest(sft):
        dock = prev["results"]
        print("docker: reusing recorded results for the identical exercises and harnesses", file=sys.stderr)
    else:
        print(f"docker: {len(slugs)} exercises x 4 runs", file=sys.stderr)
        dock = docker_sample(exs, [{"slug": s} for s in slugs], workers=workers)
        write_json(dpath, {"image": _image(), "harness_sha256": _harness_digest(sft), "results": dock})
    print("detector v2 (SFT and RL rows)…", file=sys.stderr)
    det: dict[str, dict] = {}
    for kind, rows, split in (("sft", sft, "sft_train"), ("rl", rl, "rl_problems")):
        try:
            det[kind] = detector_screen(rows, split)
        except SystemExit as e:  # fail closed: no row is screened, so none can survive
            det[kind] = {"status": "blocked", "reason": str(e), "rows": [], "clearance_granted": False}
            print(f"detector v2 blocked: {e}", file=sys.stderr)
    print("held-out dedup (SFT and RL rows)…", file=sys.stderr)
    dedup = {"sft": heldout_dedup_screen(sft), "rl": heldout_dedup_screen(rl)}
    print("training overlap…", file=sys.stderr)
    ov = training_overlap(sft)
    print("tokens…", file=sys.stderr)
    tb = token_budget(sft)
    gates = ingest_gates(sft, dock, det, dedup, tb)
    keep = {rid for rid, g in gates.items() if g["retained"]}
    sft_keep = [r for r in sft if r["id"] in keep]
    rl_keep = [r for r in rl if r["id"] in keep]
    for r in sft_keep + rl_keep:
        assert_tags(r)
    kept_tok = [t for t in tb["rows"] if t["id"] in keep]
    tb_out = {k: v for k, v in tb.items() if k != "rows"} | {
        "rows": tb["rows"], "retained": {"n": len(kept_tok), "total_tokens": sum(t["total_tokens"] for t in kept_tok),
                                         "supervised_tokens": sum(t["supervised_tokens"] for t in kept_tok),
                                         "by_context_quality": {q: {
                                             "total_tokens": sum(t["total_tokens"] for t in kept_tok
                                                                 if gates[t["id"]]["context_quality"] == q),
                                             "supervised_tokens": sum(t["supervised_tokens"] for t in kept_tok
                                                                      if gates[t["id"]]["context_quality"] == q)}
                                             for q in CONTEXT_QUALITIES}}}
    write_json(out_dir / "detector_v2_screen.json", {**det, "clearance_granted": False})
    write_json(out_dir / "heldout_dedup_screen.json", dedup)
    write_json(out_dir / "training_overlap.json", ov)
    write_json(out_dir / "token_budget.json", tb_out)
    summary = ingest_summary(gates, dock)
    write_json(out_dir / "ingest_summary.json", {
        "ingest_version": INGEST_VERSION, "adapter_version": ADAPTER_VERSION, "snapshot": rep["snapshot"],
        "detector": {k: v.get("detector", {"status": v.get("status")}) for k, v in det.items()}, "summary": summary,
        "training_overlap_flagged": ov["flagged"], "gates": gates, "clearance_granted": False,
        "holdout_use_granted": False})
    write_jsonl(out_dir / "exercism_train_only_sft.jsonl", sft_keep)
    write_jsonl(out_dir / "exercism_train_only_rl.jsonl", rl_keep)
    man = write_manifest(out_dir)
    blocked = [k for k, v in det.items() if v.get("status") == "blocked"]
    return {"summary": summary, "manifest": man, "detector_status": "blocked" if blocked else "ok"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["catalog", "sample", "tokens", "manifest", "ingest"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--reuse-docker", action="store_true",
                    help="reuse docker_results.json when the sample and every harness are byte-identical")
    ap.add_argument("--out-dir", type=Path, default=None, help="ingest only: output directory (default checkpoint 15)")
    a = ap.parse_args()
    if a.command == "ingest":
        res = cmd_ingest(a.out_dir or FULL_OUT_DIR, workers=a.workers, reuse_docker=a.reuse_docker)
        print(json.dumps(res["summary"], indent=1))
        if res["detector_status"] != "ok":
            raise SystemExit("detector v2 blocked: no row emitted")
        return
    if a.command == "catalog":
        rep = cmd_catalog()
        print(json.dumps(rep["summary"], indent=1, default=list))
        print(json.dumps(rep["sample"], indent=1))
    elif a.command == "sample":
        cmd_sample(workers=a.workers, reuse_docker=a.reuse_docker)
    elif a.command == "tokens":
        print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in cmd_tokens().items()},
                         indent=1))
    write_manifest(OUT_DIR)


if __name__ == "__main__":
    main()
