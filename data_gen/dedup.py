"""Strict fail-closed held-out contamination and family-level deduplication.

Covers:
1. `HeldOutDedup`: Mandatory fail-closed deduplication against ALL THREE public
   evaluation files listed in AGENTS.md:
   - `data/eval/swifteval/problems.jsonl` (all 28 problems, including Apple-only IDs)
   - `data/eval/humaneval_swift.jsonl` (all 158 problems)
   - `data/eval/baseline_prompts.jsonl` (all 183 rendered prompts)
   Checks exact hashes, exact & canonicalized (snake_case <-> camelCase) identifiers,
   boilerplate-stripped prompt n-grams/Jaccard/containment, and code/context/test overlap.
   Round 6 data must also pass `mbpp_path=MBPP_SWIFT_PATH` (396 tasks, evaluation only from Round 6 on). It is off by
   default because the closed Round 4 and 5 builds are pinned to the three files above. The option also compares
   assertion values with MBPP and HumanEval, which finds reworded and renamed copies that keep their test values.
2. `CorpusDedupIndex`: Fast inverted-index family and content collision checker for
   prior v3 SFT/RL datasets, intra-Round-4 family clustering (variants, repairs,
   context splits, weighted copies), and cross-split leakage audits.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

REPO = Path(__file__).resolve().parents[1]
SWIFTEVAL_PATH = REPO / "data/eval/swifteval/problems.jsonl"
HUMANEVAL_PATH = REPO / "data/eval/humaneval_swift.jsonl"
BASELINE_PROMPTS_PATH = REPO / "data/eval/baseline_prompts.jsonl"
MBPP_SWIFT_PATH = REPO / "data/eval/mbpp_swift.jsonl"

WORD_RE = re.compile(r"[a-z0-9_]+")
FUNC_RE = re.compile(r"\bfunc\s+([A-Za-z_]\w*)\s*[<(]")
TYPE_RE = re.compile(r"\b(?:class|struct|enum|protocol|actor|typealias)\s+([A-Za-z_]\w*)")
SWIFT_FENCE_ALL_RE = re.compile(r"```(?:swift)?[^\n]*\n(.*?)```", re.S | re.I)
TOP_DECL_LINE_RE = re.compile(
    r"^\s*(?:@\w+(?:\([^)]*\))?\s*)*"
    r"(?:(?:public|internal|private|fileprivate|open|final|indirect|nonisolated)\s+)*"
    r"(protocol|enum|struct|class|actor|typealias|func)\s+([A-Za-z_]\w*)([^\n{]*)",
    re.M,
)
ENTRYPOINT_SECTION_RE = re.compile(
    r"Implement this (?:declaration|function):\s*```(?:swift)?[^\n]*\n(.*?)```",
    re.S | re.I,
)
CONTEXT_SECTION_RE = re.compile(
    r"These declarations already exist\. Use them but do not repeat them:\s*```(?:swift)?[^\n]*\n(.*?)```",
    re.S | re.I,
)

# Shared prompt wrapper phrases stripped before n-gram/Jaccard similarity checks
# so boilerplate instructions neither trigger false positives nor dilute task overlap.
PROMPT_BOILERPLATE_PHRASES: tuple[str, ...] = (
    "Write Swift code for the following task.",
    "Write a Swift function for the following task.",
    "These declarations already exist. Use them but do not repeat them:",
    "Implement this declaration:",
    "Implement this function:",
    (
        "Return only the complete Swift implementation (including the full function "
        "declaration and any needed imports or helpers) in a single ```swift code block."
    ),
    "Return only the complete Swift implementation in a single ```swift code block.",
    "Do not include tests, example usage, or a main function.",
    "Do not include tests, assert statements, or example usage.",
    "Complete the following Swift function.",
)

# The opening nearly every MBPP task shares. Left in, it alone matches unrelated "Write a function to ..." requests.
MBPP_STEM_RE = re.compile(r"^\s*write\s+a\s+(?:swiftthon\s+)?function\s+(?:(?:to|that|which|for)\s+)?", re.I)
# MultiPL-E rewrote these words for Swift. Python source data keeps the originals, so both sides are mapped.
LITERAL_RE = re.compile(r'"(?:[^"\\]|\\.)*"|(?<![\w.])-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|\b(?:true|false|nil)\b')
MBPP_WORDS = {"list": "array", "lists": "arrays", "none": "nil", "swiftthon": "python"}

# Generic short names & Swift stdlib types that legitimately appear in unrelated Swift code
GENERIC_NAMES: set[str] = {
    "parse", "generate", "calculate", "execute", "retry", "memoize",
    "stack", "cache", "node", "tree", "graph", "list", "queue",
    "solution", "helper", "main", "test", "event", "state", "value",
    "error", "result", "item", "entry", "data", "json", "sort", "search",
    "filter", "map", "reduce", "count", "sum", "min", "max", "check",
    "encode", "decode", "encrypt", "decrypt", "format", "convert",
    "f", "g", "h", "add", "sub", "mul", "div", "fib", "solve",
    "median", "prime", "gcd", "lcm", "strlen", "prod",
    # Common Swift standard library / Foundation types and protocol names
    "array", "string", "dictionary", "double", "float", "optional",
    "character", "substring", "collection", "sequence", "iterator",
    "comparable", "equatable", "hashable", "codable", "encodable",
    "decodable", "sendable", "identifiable", "anyobject", "foundation",
    "nslock", "dispatchqueue", "decimal", "timeinterval", "codingkeys",
    "element", "scalar", "output", "input", "context", "config",
    "record", "payload", "request", "response", "status", "action",
    "policy", "engine", "manager", "service", "client", "server",
    "store", "router", "parser", "writer", "reader", "buffer",
    "insert", "remove", "update", "append", "contains", "evaluate",
    "validate", "collect", "snapshot", "backtrack", "reset", "clear",
    "create", "delete", "lookup", "dispatch", "process", "handle",
    "render", "stringify", "serialize", "deserialize", "normalize",
}

LINEAGE_KEYS: tuple[str, ...] = (
    "family_id",
    "base_family_id",
    "root_id",
    "parent_id",
    "origin_id",
    "source_id",
)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonicalize_identifier(name: str) -> str:
    """Normalize snake_case and camelCase identifiers into one canonical form."""
    return name.replace("_", "").lower()


def strip_prompt_boilerplate(text: str) -> str:
    """Remove fixed prompt template framing and code fence tags."""
    s = text
    for phrase in PROMPT_BOILERPLATE_PHRASES:
        s = s.replace(phrase, " ")
    s = re.sub(r"```[A-Za-z0-9_+-]*", " ", s)
    s = re.sub(r"(?m)^\s*Task:\s*", " ", s)
    return s


def strip_swift_comments(code: str) -> str:
    """Strip Swift // line comments and /* ... */ block comments while preserving string literals."""
    out: list[str] = []
    i = 0
    n = len(code)
    in_str = False
    escape = False
    block_depth = 0

    while i < n:
        ch = code[i]
        nxt = code[i + 1] if i + 1 < n else ""

        if block_depth > 0:
            if ch == "/" and nxt == "*":
                block_depth += 1
                i += 2
            elif ch == "*" and nxt == "/":
                block_depth -= 1
                i += 2
                out.append(" ")
            else:
                if ch == "\n":
                    out.append("\n")
                i += 1
            continue

        if in_str:
            out.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            i += 1
            continue

        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
            continue

        if ch == "/" and nxt == "/":
            i += 2
            while i < n and code[i] != "\n":
                i += 1
            out.append(" ")
            continue

        if ch == "/" and nxt == "*":
            block_depth = 1
            i += 2
            continue

        out.append(ch)
        i += 1

    return "".join(out)


def normalize_text(text: str) -> str:
    return " ".join(text.strip().lower().split())


def normalize_swift_code(code: str) -> str:
    if not code or not code.strip():
        return ""
    stripped = strip_swift_comments(code)
    return " ".join(stripped.strip().lower().split())


def extract_all_fenced_or_raw(text: str) -> str:
    if not text:
        return ""
    blocks = [m.group(1).strip() for m in SWIFT_FENCE_ALL_RE.finditer(text) if m.group(1).strip()]
    return "\n\n".join(blocks) if blocks else text.strip()


def _norm_words(text: str) -> list[str]:
    return WORD_RE.findall(text.lower())


def _is_lexical_ngram(gram: tuple[str, ...]) -> bool:
    """Require at least two alphabetic words (len >= 3) so numeric arrays like [0,1,0,1,0,1] don't collide."""
    alpha_words = sum(1 for tok in gram if len(tok) >= 3 and any(c.isalpha() for c in tok))
    return alpha_words >= 2


def _ngrams(words: list[str], n: int = 6, *, lexical_only: bool = False) -> set[tuple[str, ...]]:
    if len(words) < n:
        return set()
    grams = (tuple(words[i : i + n]) for i in range(len(words) - n + 1))
    if lexical_only:
        return {g for g in grams if _is_lexical_ngram(g)}
    return set(grams)


def _extract_identifiers(text: str) -> set[str]:
    ids = {m.group(1).lower() for m in FUNC_RE.finditer(text)}
    ids |= {m.group(1).lower() for m in TYPE_RE.finditer(text)}
    return {x for x in ids if len(x) >= 6 and x not in GENERIC_NAMES}


def _extract_canonical_identifiers(text: str) -> set[str]:
    raw = {m.group(1) for m in FUNC_RE.finditer(text)}
    raw |= {m.group(1) for m in TYPE_RE.finditer(text)}
    out: set[str] = set()
    for ident in raw:
        low = ident.lower()
        canon = canonicalize_identifier(ident)
        if len(canon) >= 6 and low not in GENERIC_NAMES and canon not in GENERIC_NAMES:
            out.add(canon)
    return out


def extract_decl_signatures(text: str) -> set[str]:
    """Extract normalized top-level Swift declaration headers for non-generic symbols."""
    cleaned = strip_swift_comments(text)
    sigs: set[str] = set()
    for m in TOP_DECL_LINE_RE.finditer(cleaned):
        kind = m.group(1).lower()
        name = m.group(2)
        rest = m.group(3) or ""
        low = name.lower()
        canon = canonicalize_identifier(name)
        if len(canon) < 6 or low in GENERIC_NAMES or canon in GENERIC_NAMES:
            continue
        # Skip generic *Error enums that only declare `: Error` / `: Error, Equatable`
        if kind == "enum" and canon.endswith("error"):
            continue
        header = " ".join(f"{kind} {canon} {rest}".lower().split())
        if len(header) >= 16:
            sigs.add(header)
    return sigs


def assertion_values(tests: str) -> set[tuple[str, ...]]:
    """The sorted literals of each one-line assertion, so names, labels and order do not matter. Assertions with a
    single value, such as `assert(ok == true)`, identify nothing and are left out."""
    out = set()
    for line in tests.splitlines():
        if "assert(" in line:
            lits = [x if x[0] in '"tfn' else repr(float(x)) for x in LITERAL_RE.findall(line)]
            if len(lits) >= 2:
                out.add(tuple(sorted(lits)))
    return out


def _is_counting_run(values: tuple[str, ...]) -> bool:
    """Only small consecutive whole numbers, like [1, 2, 3, 4]: common in unrelated tests."""
    if any(v[0] in '"tfn' for v in values):
        return False
    nums = sorted({float(v) for v in values})
    return 0 <= nums[0] and nums[-1] <= 9 and nums == [nums[0] + i for i in range(len(nums))]


def same_test_values(shared: set[tuple[str, ...]]) -> bool:
    """Limits measured on 2026-12-22: finds 394 of 396 MBPP and 158 of 158 HumanEval tasks when renamed and reworded,
    and flags 25 of 835 Round 5 rows."""
    size = {k: sum(map(len, k)) for k in shared}
    return (len(shared) >= 3 or (len(shared) >= 2 and sum(size.values()) >= 20)
            or any(n >= 24 and not _is_counting_run(k) for k, n in size.items()))


def _mbpp_words(text: str) -> list[str]:
    return [MBPP_WORDS.get(w, w) for w in _norm_words(text)]


def _split_mbpp_prompt(prompt: str) -> tuple[str, str]:
    """(description without its stock opening, signature) of one MBPP-Swift prompt."""
    lines = prompt.splitlines()
    doc = " ".join(x.strip()[3:].strip() for x in lines if x.strip().startswith("///"))
    code = "\n".join(x for x in lines if not x.strip().startswith("///"))
    return MBPP_STEM_RE.sub("", doc), code


def _load_jsonl_required(path: Path, *, require_file: bool, label: str) -> list[dict]:
    if not path.exists():
        if require_file:
            raise FileNotFoundError(f"Required {label} file is missing: {path}")
        return []
    rows: list[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON in {path}:{lineno}: {e}") from e
    if require_file and not rows:
        raise ValueError(f"Required {label} file is empty: {path}")
    return rows


class HeldOutDedup:
    """Checks candidate Swift training/eval pairs against all three public held-out files.

    Fails closed by default (`require_files=True`) if any of SwiftEval, HumanEval-Swift,
    or `baseline_prompts.jsonl` is missing or empty.
    """

    def __init__(
        self,
        swifteval_path: Path = SWIFTEVAL_PATH,
        humaneval_path: Path = HUMANEVAL_PATH,
        baseline_prompts_path: Path = BASELINE_PROMPTS_PATH,
        ngram_n: int = 6,
        max_ngram_overlap: int = 3,
        max_combined_ngram_overlap: int = 4,
        max_jaccard: float = 0.40,
        max_containment: float = 0.78,
        min_containment_tokens: int = 12,
        require_files: bool = True,
        mbpp_path: Path | None = None,
    ) -> None:
        self.swifteval_path = Path(swifteval_path)
        self.humaneval_path = Path(humaneval_path)
        self.baseline_prompts_path = Path(baseline_prompts_path)
        self.ngram_n = ngram_n
        self.max_ngram_overlap = max_ngram_overlap
        self.max_combined_ngram_overlap = max_combined_ngram_overlap
        self.max_jaccard = max_jaccard
        self.max_containment = max_containment
        self.min_containment_tokens = min_containment_tokens
        self.require_files = require_files

        self.held_out_texts: list[tuple[str, set[str], set[tuple[str, ...]]]] = []
        self.held_out_test_ngrams: list[tuple[str, set[tuple[str, ...]]]] = []
        self.held_out_phrases: list[tuple[str, str]] = []
        self.held_out_values: list[tuple[str, set[tuple[str, ...]]]] = []
        self.held_out_hashes: dict[str, str] = {}
        self.blocked_ids: set[str] = set()
        self.blocked_canon_ids: dict[str, str] = {}
        self.source_hashes: dict[str, str] = {}
        self.source_counts: dict[str, int] = {}

        se_rows = _load_jsonl_required(self.swifteval_path, require_file=require_files, label="swifteval")
        if self.swifteval_path.exists():
            self.source_hashes["swifteval"] = file_sha256(self.swifteval_path)
            self.source_counts["swifteval"] = len(se_rows)
        for r in se_rows:
            label = f"swifteval:{r['id']}"
            blob = "\n".join(filter(None, [r.get("query", ""), r.get("context") or "", r.get("entrypoint", "")]))
            self._add_held_out(label, blob, raw_hash_texts=[r.get("query", ""), r.get("context") or "", blob])
            if r.get("tests"):
                self._add_held_out_tests(label, r["tests"])

        he_rows = _load_jsonl_required(self.humaneval_path, require_file=require_files, label="humaneval_swift")
        if self.humaneval_path.exists():
            self.source_hashes["humaneval_swift"] = file_sha256(self.humaneval_path)
            self.source_counts["humaneval_swift"] = len(he_rows)
        for r in he_rows:
            label = f"humaneval:{r['name']}"
            prompt = r.get("prompt", "")
            self._add_held_out(label, prompt, raw_hash_texts=[prompt])
            if r.get("tests"):
                self._add_held_out_tests(label, r["tests"])

        bp_rows = _load_jsonl_required(
            self.baseline_prompts_path,
            require_file=require_files,
            label="baseline_prompts",
        )
        if self.baseline_prompts_path.exists():
            self.source_hashes["baseline_prompts"] = file_sha256(self.baseline_prompts_path)
            self.source_counts["baseline_prompts"] = len(bp_rows)
        for r in bp_rows:
            label = f"baseline_prompt:{r.get('benchmark', 'unknown')}:{r.get('problem_id', 'unknown')}"
            user_text = r.get("user", "")
            self._add_held_out(label, user_text, raw_hash_texts=[user_text])

        if mbpp_path is not None:  # asked for, so always required
            mb_rows = _load_jsonl_required(Path(mbpp_path), require_file=True, label="mbpp_swift")
            self.source_hashes["mbpp_swift"] = file_sha256(Path(mbpp_path))
            self.source_counts["mbpp_swift"] = len(mb_rows)
            self.held_out_values = [(f"{bench}:{r['name']}", assertion_values(r["tests"]))
                                    for bench, rows in (("mbpp", mb_rows), ("humaneval", he_rows)) for r in rows]
            for r in mb_rows:
                label = f"mbpp:{r['name']}"
                description, signature = _split_mbpp_prompt(r["prompt"])
                self._add_held_out(label, f"{description}\n{signature}", raw_hash_texts=[r["prompt"]])
                self.held_out_phrases.append((label, f" {' '.join(_mbpp_words(description))} "))
                self._add_held_out_tests(label, r["tests"])

    def _add_held_out(
        self,
        label: str,
        text: str,
        *,
        raw_hash_texts: Iterable[str] = (),
    ) -> None:
        stripped = strip_prompt_boilerplate(text)
        words = _norm_words(stripped)
        self.held_out_texts.append((label, set(words), _ngrams(words, self.ngram_n, lexical_only=True)))
        self.blocked_ids |= _extract_identifiers(text)
        for canon in _extract_canonical_identifiers(text):
            self.blocked_canon_ids.setdefault(canon, label)

        for raw in raw_hash_texts:
            norm = normalize_text(raw)
            if len(norm) >= 24:
                self.held_out_hashes.setdefault(text_sha256(norm), label)
            norm_s = normalize_text(strip_prompt_boilerplate(raw))
            if len(norm_s) >= 24:
                self.held_out_hashes.setdefault(text_sha256(norm_s), label)

    def _add_held_out_tests(self, label: str, tests: str) -> None:
        norm = normalize_swift_code(tests)
        if len(norm) >= 32:
            self.held_out_hashes.setdefault(text_sha256(norm), f"{label}:tests")
        words = _norm_words(strip_swift_comments(tests))
        ng = _ngrams(words, self.ngram_n, lexical_only=True)
        if ng:
            self.held_out_test_ngrams.append((f"{label}:tests", ng))

    def check(
        self,
        prompt: str,
        response: str = "",
        *,
        context: str = "",
        tests: str = "",
        entrypoint: str = "",
    ) -> tuple[bool, str]:
        """Return (is_contaminated, reason)."""
        # 1. Exact normalized hash matches on any field
        for field_name, raw_val in (
            ("prompt", prompt),
            ("context", context),
            ("response", response),
            ("tests", tests),
        ):
            if not raw_val:
                continue
            for candidate_norm in (
                normalize_text(raw_val),
                normalize_text(strip_prompt_boilerplate(raw_val)),
                normalize_swift_code(raw_val) if field_name != "prompt" else "",
            ):
                if len(candidate_norm) >= 24:
                    h = text_sha256(candidate_norm)
                    if h in self.held_out_hashes:
                        return True, f"exact_hash:{field_name}:{self.held_out_hashes[h]}"

        # 2. Exact and canonicalized (snake_case <-> camelCase) identifier matches
        combined = "\n".join(filter(None, [prompt, context, entrypoint, response, tests]))
        cand_ids = _extract_identifiers(combined)
        hit_ids = cand_ids & self.blocked_ids
        if hit_ids:
            return True, f"identifier_match:{sorted(hit_ids)[0]}"

        cand_canon = _extract_canonical_identifiers(combined)
        hit_canon = sorted(cand_canon & self.blocked_canon_ids.keys())
        if hit_canon:
            c = hit_canon[0]
            return True, f"canonical_identifier_match:{c}:{self.blocked_canon_ids[c]}"

        # 3. A whole MBPP description inside the prompt, whatever the function is called
        if self.held_out_phrases:
            words = f" {' '.join(_mbpp_words(prompt))} "
            for label, phrase in self.held_out_phrases:
                if phrase in words:
                    return True, f"description:{label}"

        # 4. Boilerplate-stripped prompt n-grams, Jaccard, and containment
        p_stripped = strip_prompt_boilerplate(prompt)
        p_words = _norm_words(p_stripped)
        p_set = set(p_words)
        p_ngrams = _ngrams(p_words, self.ngram_n, lexical_only=True)

        comb_stripped = strip_prompt_boilerplate(combined)
        c_words = _norm_words(comb_stripped)
        c_ngrams = _ngrams(c_words, self.ngram_n, lexical_only=True)

        for label, h_set, h_ngrams in self.held_out_texts:
            if p_ngrams and h_ngrams:
                overlap = len(p_ngrams & h_ngrams)
                if overlap >= self.max_ngram_overlap:
                    return True, f"ngram_overlap:{label}:{overlap}"
            if c_ngrams and h_ngrams:
                c_overlap = len(c_ngrams & h_ngrams)
                if c_overlap >= self.max_combined_ngram_overlap:
                    return True, f"combined_ngram_overlap:{label}:{c_overlap}"
            if p_set and h_set:
                jacc = len(p_set & h_set) / max(1, len(p_set | h_set))
                if jacc >= self.max_jaccard:
                    return True, f"jaccard:{label}:{jacc:.2f}"
                min_sz = min(len(p_set), len(h_set))
                if min_sz >= self.min_containment_tokens:
                    cont = len(p_set & h_set) / min_sz
                    if cont >= self.max_containment:
                        return True, f"containment:{label}:{cont:.2f}"

        # 5. Held-out test suite n-gram overlap (catches copied test harnesses)
        if tests or response:
            t_words = _norm_words(strip_swift_comments(f"{response}\n{tests}"))
            t_ngrams = _ngrams(t_words, self.ngram_n, lexical_only=True)
            if t_ngrams:
                for label, h_tng in self.held_out_test_ngrams:
                    overlap = len(t_ngrams & h_tng)
                    if overlap >= self.max_combined_ngram_overlap:
                        return True, f"test_ngram_overlap:{label}:{overlap}"

        # 6. The same inputs and results as a benchmark task, under any name or wording
        if self.held_out_values and (values := assertion_values(tests)):
            for label, held in self.held_out_values:
                if same_test_values(shared := values & held):
                    return True, f"test_values:{label}:{len(shared)}"

        return False, ""


@dataclass(frozen=True)
class RecordFingerprint:
    """Normalized lineage + text + code fingerprint for family/corpus deduplication."""

    label: str
    record_id: str
    family_id: str
    lineage_ids: frozenset[str]
    prompt_raw_hash: str
    prompt_stripped_hash: str
    code_norm_hash: str
    context_norm_hash: str
    tests_norm_hash: str
    entrypoint_norm_hash: str
    prompt_words: frozenset[str]
    prompt_ngrams: frozenset[tuple[str, ...]]
    code_5grams: frozenset[tuple[str, ...]]
    code_ngrams: frozenset[tuple[str, ...]]
    decl_signatures: frozenset[str]


def extract_prompt_context_and_entrypoint(prompt: str) -> tuple[str, str]:
    """Extract embedded context and entrypoint blocks from a rendered prompt, if present."""
    ctx_m = CONTEXT_SECTION_RE.search(prompt)
    ent_m = ENTRYPOINT_SECTION_RE.search(prompt)
    ctx = ctx_m.group(1).strip() if ctx_m else ""
    ent = ent_m.group(1).strip() if ent_m else ""
    return ctx, ent


def fingerprint_record(
    record: dict,
    *,
    label: str = "",
    prompt_ngram_n: int = 6,
    code_ngram_n: int = 7,
) -> RecordFingerprint:
    """Build a canonical fingerprint for SFT, RL, eval, repair, or context-split rows."""
    rec_id = str(record.get("id") or record.get("problem_id") or record.get("seed_id") or "").strip()
    fam_id = str(record.get("family_id") or "").strip()
    lineage: set[str] = set()
    for k in LINEAGE_KEYS:
        val = record.get(k)
        if val is not None and str(val).strip():
            lineage.add(str(val).strip())

    prompt = str(record.get("user") or record.get("prompt") or record.get("query") or "")
    embedded_ctx, embedded_ent = extract_prompt_context_and_entrypoint(prompt)

    context = str(record.get("context") or embedded_ctx or "")
    entrypoint = str(record.get("entrypoint") or embedded_ent or "")
    raw_resp = str(record.get("assistant") or record.get("solution") or record.get("response") or "")
    code_only = extract_all_fenced_or_raw(raw_resp)
    tests = str(record.get("tests") or "")

    prompt_raw_norm = normalize_text(prompt)
    prompt_stripped = strip_prompt_boilerplate(prompt)
    prompt_stripped_norm = normalize_text(prompt_stripped)
    code_norm = normalize_swift_code(code_only)
    context_norm = normalize_swift_code(context)
    tests_norm = normalize_swift_code(tests)
    entrypoint_norm = normalize_swift_code(entrypoint)

    p_words = _norm_words(prompt_stripped)
    combined_code = "\n".join(filter(None, [context, code_only, tests]))
    c_words = _norm_words(strip_swift_comments(combined_code))
    decl_sigs = extract_decl_signatures("\n".join(filter(None, [entrypoint, context, code_only])))

    return RecordFingerprint(
        label=label or rec_id or "unnamed",
        record_id=rec_id,
        family_id=fam_id,
        lineage_ids=frozenset(lineage),
        prompt_raw_hash=text_sha256(prompt_raw_norm) if len(prompt_raw_norm) >= 20 else "",
        prompt_stripped_hash=text_sha256(prompt_stripped_norm) if len(prompt_stripped_norm) >= 20 else "",
        code_norm_hash=text_sha256(code_norm) if len(code_norm) >= 30 else "",
        context_norm_hash=text_sha256(context_norm) if len(context_norm) >= 25 else "",
        tests_norm_hash=text_sha256(tests_norm) if len(tests_norm) >= 25 else "",
        entrypoint_norm_hash=text_sha256(entrypoint_norm) if len(entrypoint_norm) >= 14 else "",
        prompt_words=frozenset(p_words),
        prompt_ngrams=frozenset(_ngrams(p_words, prompt_ngram_n, lexical_only=True)),
        code_5grams=frozenset(_ngrams(c_words, 5, lexical_only=True)),
        code_ngrams=frozenset(_ngrams(c_words, code_ngram_n, lexical_only=True)),
        decl_signatures=frozenset(decl_sigs),
    )


class CorpusDedupIndex:
    """Inverted-index family & content collision detector across Swift corpora/splits.

    Catches:
      - Family/lineage/ID collisions (variants, repairs, context splits, weighted copies)
      - Exact prompt, code, context, test, and entrypoint hashes
      - Boilerplate-stripped prompt 6-gram overlap, Jaccard, and containment
      - Comment-stripped code+context 7-gram overlap and 5-gram containment
        (catches context splits & repairs even when family_id/prompt are altered)
      - Non-generic top-level declaration header collisions
    """

    def __init__(
        self,
        *,
        prompt_ngram_n: int = 6,
        code_ngram_n: int = 7,
        min_prompt_ngram_overlap: int = 4,
        min_code_ngram_overlap: int = 10,
        max_prompt_jaccard: float = 0.45,
        max_prompt_containment: float = 0.78,
        min_prompt_containment_tokens: int = 12,
        max_code_ngram_containment: float = 0.45,
        min_code_5grams: int = 12,
    ) -> None:
        self.prompt_ngram_n = prompt_ngram_n
        self.code_ngram_n = code_ngram_n
        self.min_prompt_ngram_overlap = min_prompt_ngram_overlap
        self.min_code_ngram_overlap = min_code_ngram_overlap
        self.max_prompt_jaccard = max_prompt_jaccard
        self.max_prompt_containment = max_prompt_containment
        self.min_prompt_containment_tokens = min_prompt_containment_tokens
        self.max_code_ngram_containment = max_code_ngram_containment
        self.min_code_5grams = min_code_5grams

        self.entries: list[RecordFingerprint] = []
        self._by_record_id: dict[str, list[int]] = defaultdict(list)
        self._by_lineage: dict[str, list[int]] = defaultdict(list)
        self._by_prompt_raw: dict[str, list[int]] = defaultdict(list)
        self._by_prompt_stripped: dict[str, list[int]] = defaultdict(list)
        self._by_code_hash: dict[str, list[int]] = defaultdict(list)
        self._by_context_hash: dict[str, list[int]] = defaultdict(list)
        self._by_tests_hash: dict[str, list[int]] = defaultdict(list)
        self._by_entrypoint_hash: dict[str, list[int]] = defaultdict(list)
        self._by_decl_sig: dict[str, list[int]] = defaultdict(list)
        self._by_prompt_ng: dict[tuple[str, ...], list[int]] = defaultdict(list)
        self._by_code_ng: dict[tuple[str, ...], list[int]] = defaultdict(list)
        self._by_code_5g: dict[tuple[str, ...], list[int]] = defaultdict(list)
        self._by_prompt_word: dict[str, list[int]] = defaultdict(list)

    def add_fingerprint(self, fp: RecordFingerprint) -> int:
        idx = len(self.entries)
        self.entries.append(fp)
        if fp.record_id:
            self._by_record_id[fp.record_id].append(idx)
        for lid in fp.lineage_ids:
            self._by_lineage[lid].append(idx)
        if fp.prompt_raw_hash:
            self._by_prompt_raw[fp.prompt_raw_hash].append(idx)
        if fp.prompt_stripped_hash:
            self._by_prompt_stripped[fp.prompt_stripped_hash].append(idx)
        if fp.code_norm_hash:
            self._by_code_hash[fp.code_norm_hash].append(idx)
        if fp.context_norm_hash:
            self._by_context_hash[fp.context_norm_hash].append(idx)
        if fp.tests_norm_hash:
            self._by_tests_hash[fp.tests_norm_hash].append(idx)
        if fp.entrypoint_norm_hash:
            self._by_entrypoint_hash[fp.entrypoint_norm_hash].append(idx)
        for sig in fp.decl_signatures:
            self._by_decl_sig[sig].append(idx)
        for ng in fp.prompt_ngrams:
            self._by_prompt_ng[ng].append(idx)
        for ng in fp.code_ngrams:
            self._by_code_ng[ng].append(idx)
        for ng in fp.code_5grams:
            self._by_code_5g[ng].append(idx)
        for w in fp.prompt_words:
            if len(w) >= 4:
                self._by_prompt_word[w].append(idx)
        return idx

    def add_record(self, record: dict, *, label: str = "") -> RecordFingerprint:
        fp = fingerprint_record(
            record,
            label=label,
            prompt_ngram_n=self.prompt_ngram_n,
            code_ngram_n=self.code_ngram_n,
        )
        self.add_fingerprint(fp)
        return fp

    def add_jsonl(self, path: Path, *, prefix: str, require_file: bool = True) -> int:
        rows = _load_jsonl_required(path, require_file=require_file, label=prefix)
        for i, r in enumerate(rows):
            rid = str(r.get("id") or r.get("problem_id") or r.get("seed_id") or i)
            self.add_record(r, label=f"{prefix}:{rid}")
        return len(rows)

    def find_matches(
        self,
        fp: RecordFingerprint,
        *,
        exclude_indices: set[int] | None = None,
        allow_same_family: bool = False,
    ) -> list[tuple[int, str]]:
        """Return list of (entry_index, reason) collisions against the index."""
        excluded = exclude_indices or set()
        hits: dict[int, str] = {}

        def _record_hit(idx: int, reason: str) -> None:
            if idx in excluded or idx in hits:
                return
            if allow_same_family and fp.family_id and self.entries[idx].family_id == fp.family_id:
                return
            hits[idx] = reason

        # 1. Lineage & exact ID checks
        if not allow_same_family:
            for lid in fp.lineage_ids:
                for idx in self._by_lineage.get(lid, ()):
                    _record_hit(idx, f"lineage_match:{lid}")
            if fp.record_id:
                for idx in self._by_record_id.get(fp.record_id, ()):
                    _record_hit(idx, f"record_id_match:{fp.record_id}")

        # 2. Exact content hashes
        for h_val, table, tag in (
            (fp.prompt_raw_hash, self._by_prompt_raw, "exact_prompt_raw_hash"),
            (fp.prompt_stripped_hash, self._by_prompt_stripped, "exact_prompt_hash"),
            (fp.code_norm_hash, self._by_code_hash, "exact_code_hash"),
            (fp.context_norm_hash, self._by_context_hash, "exact_context_hash"),
            (fp.tests_norm_hash, self._by_tests_hash, "exact_tests_hash"),
            (fp.entrypoint_norm_hash, self._by_entrypoint_hash, "exact_entrypoint_hash"),
        ):
            if h_val:
                for idx in table.get(h_val, ()):
                    _record_hit(idx, tag)

        # 3. Non-generic top-level declaration headers
        for sig in fp.decl_signatures:
            for idx in self._by_decl_sig.get(sig, ()):
                _record_hit(idx, f"decl_signature_match:{sig[:64]}")

        # 4. Prompt n-gram overlap
        if fp.prompt_ngrams:
            counts: dict[int, int] = defaultdict(int)
            for ng in fp.prompt_ngrams:
                for idx in self._by_prompt_ng.get(ng, ()):
                    counts[idx] += 1
            for idx, ov in counts.items():
                if ov >= self.min_prompt_ngram_overlap:
                    _record_hit(idx, f"prompt_ngram_overlap:{ov}")

        # 5. Code+context+tests n-gram overlap
        if fp.code_ngrams:
            counts = defaultdict(int)
            for ng in fp.code_ngrams:
                for idx in self._by_code_ng.get(ng, ()):
                    counts[idx] += 1
            for idx, ov in counts.items():
                if ov >= self.min_code_ngram_overlap:
                    _record_hit(idx, f"code_ngram_overlap:{ov}")

        # 6. Prompt Jaccard & containment (candidate prefilter via shared words >= 4 chars)
        if fp.prompt_words:
            cand_counts: dict[int, int] = defaultdict(int)
            for w in fp.prompt_words:
                if len(w) >= 4:
                    for idx in self._by_prompt_word.get(w, ()):
                        if idx not in excluded and idx not in hits:
                            cand_counts[idx] += 1
            for idx, shared_long in cand_counts.items():
                if shared_long < 4:
                    continue
                other = self.entries[idx]
                inter = len(fp.prompt_words & other.prompt_words)
                union = len(fp.prompt_words | other.prompt_words)
                jacc = inter / max(1, union)
                if jacc >= self.max_prompt_jaccard:
                    _record_hit(idx, f"prompt_jaccard:{jacc:.2f}")
                    continue
                min_sz = min(len(fp.prompt_words), len(other.prompt_words))
                if min_sz >= self.min_prompt_containment_tokens:
                    cont = inter / min_sz
                    if cont >= self.max_prompt_containment:
                        _record_hit(idx, f"prompt_containment:{cont:.2f}")

        # 7. Code+context 5-gram containment (catches context splits & small edits/repairs)
        if len(fp.code_5grams) >= self.min_code_5grams:
            shared_5g: dict[int, int] = defaultdict(int)
            for ng in fp.code_5grams:
                for idx in self._by_code_5g.get(ng, ()):
                    if idx not in excluded and idx not in hits:
                        shared_5g[idx] += 1
            for idx, ov in shared_5g.items():
                other = self.entries[idx]
                min_sz = min(len(fp.code_5grams), len(other.code_5grams))
                if min_sz < self.min_code_5grams:
                    continue
                cont = ov / min_sz
                if cont >= self.max_code_ngram_containment:
                    _record_hit(idx, f"code_ngram_containment:{cont:.2f}")

        return sorted(hits.items(), key=lambda x: x[0])

    def check_record(
        self,
        record: dict,
        *,
        label: str = "",
        allow_same_family: bool = False,
    ) -> tuple[bool, str]:
        fp = fingerprint_record(
            record,
            label=label,
            prompt_ngram_n=self.prompt_ngram_n,
            code_ngram_n=self.code_ngram_n,
        )
        matches = self.find_matches(fp, allow_same_family=allow_same_family)
        if not matches:
            return False, ""
        idx, reason = matches[0]
        return True, f"{reason}->{self.entries[idx].label}"
