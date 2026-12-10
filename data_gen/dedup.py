"""Strict held-out contamination filter against SwiftEval and HumanEval-Swift.

Every public or teacher-synthesized Swift training example must pass `is_contaminated() == False`
before entering any SFT or GRPO dataset.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SWIFTEVAL_PATH = REPO / "data/eval/swifteval/problems.jsonl"
HUMANEVAL_PATH = REPO / "data/eval/humaneval_swift.jsonl"

WORD_RE = re.compile(r"[a-z0-9_]+")
FUNC_RE = re.compile(r"\bfunc\s+([A-Za-z_]\w*)\s*[<(]")
TYPE_RE = re.compile(r"\b(?:class|struct|enum|protocol|actor)\s+([A-Za-z_]\w*)")

# Generic short names that legitimately appear in unrelated Swift code
GENERIC_NAMES = {
    "parse", "generate", "calculate", "execute", "retry", "memoize",
    "stack", "cache", "node", "tree", "graph", "list", "queue",
    "solution", "helper", "main", "test", "event", "state", "value",
    "error", "result", "item", "entry", "data", "json", "sort", "search",
    "filter", "map", "reduce", "count", "sum", "min", "max", "check",
    "encode", "decode", "encrypt", "decrypt", "format", "convert",
    "f", "g", "h", "add", "sub", "mul", "div", "fib", "solve",
    "median", "prime", "gcd", "lcm", "lcm", "strlen", "prod",
}


def _norm_words(text: str) -> list[str]:
    return WORD_RE.findall(text.lower())


def _ngrams(words: list[str], n: int = 6) -> set[tuple[str, ...]]:
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def _extract_identifiers(text: str) -> set[str]:
    ids = {m.group(1).lower() for m in FUNC_RE.finditer(text)}
    ids |= {m.group(1).lower() for m in TYPE_RE.finditer(text)}
    return {x for x in ids if len(x) >= 6 and x not in GENERIC_NAMES}


class HeldOutDedup:
    """Checks candidate (prompt, code) training pairs against all held-out eval problems."""

    def __init__(
        self,
        swifteval_path: Path = SWIFTEVAL_PATH,
        humaneval_path: Path = HUMANEVAL_PATH,
        ngram_n: int = 6,
        max_ngram_overlap: int = 3,
        max_jaccard: float = 0.40,
    ) -> None:
        self.ngram_n = ngram_n
        self.max_ngram_overlap = max_ngram_overlap
        self.max_jaccard = max_jaccard
        self.held_out_texts: list[tuple[str, set[str], set[tuple[str, ...]]]] = []
        self.blocked_ids: set[str] = set()

        if swifteval_path.exists():
            with open(swifteval_path, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    blob = "\n".join(filter(None, [r.get("query", ""), r.get("context") or "", r.get("entrypoint", "")]))
                    self._add_held_out(f"swifteval:{r['id']}", blob)

        if humaneval_path.exists():
            with open(humaneval_path, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    self._add_held_out(f"humaneval:{r['name']}", r.get("prompt", ""))

    def _add_held_out(self, label: str, text: str) -> None:
        words = _norm_words(text)
        self.held_out_texts.append((label, set(words), _ngrams(words, self.ngram_n)))
        self.blocked_ids |= _extract_identifiers(text)

    def check(self, prompt: str, response: str = "") -> tuple[bool, str]:
        """Return (is_contaminated, reason)."""
        combined = f"{prompt}\n{response}"
        cand_ids = _extract_identifiers(combined)
        hit_ids = cand_ids & self.blocked_ids
        if hit_ids:
            return True, f"identifier_match:{sorted(hit_ids)[0]}"

        p_words = _norm_words(prompt)
        p_set = set(p_words)
        p_ngrams = _ngrams(p_words, self.ngram_n)

        for label, h_set, h_ngrams in self.held_out_texts:
            if p_ngrams and h_ngrams:
                overlap = len(p_ngrams & h_ngrams)
                if overlap >= self.max_ngram_overlap:
                    return True, f"ngram_overlap:{label}:{overlap}"
            if p_set and h_set:
                jacc = len(p_set & h_set) / max(1, len(p_set | h_set))
                if jacc >= self.max_jaccard:
                    return True, f"jaccard:{label}:{jacc:.2f}"

        return False, ""
