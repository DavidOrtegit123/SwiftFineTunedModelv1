"""Benchmark definitions, prompt export, code extraction, and Swift assembly.

Supported benchmarks:
- `swifteval`: MacPaw SwiftEval-25 (25 Linux-runnable hand-crafted Swift tasks;
  excludes Apple-only IDs 3, 23, 25).
- `humaneval_swift`: nuprl/MultiPL-E humaneval-swift (158 algorithmic Swift tasks).
- `mbpp_swift`: nuprl/MultiPL-E mbpp-swift (396 tasks, same format). Evaluation only from Round 6 on. The published
  v3 release trained on it, so it cannot fairly judge that model.
"""

from __future__ import annotations

import argparse
import json
import re
import secrets
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SWIFTEVAL_PATH = REPO / "data/eval/swifteval/problems.jsonl"
HUMANEVAL_PATH = REPO / "data/eval/humaneval_swift.jsonl"
MBPP_PATH = REPO / "data/eval/mbpp_swift.jsonl"
SHIM_PATH = Path(__file__).resolve().parent / "xctest_shim.swift"

APPLE_ONLY_SWIFTEVAL = {3, 23, 25}
PASS_MARKER = "__SWIFTBENCH_PASS__"
# Every pass marker in this repository starts with one of these. Generated code that mentions one is never a pass.
MARKER_PREFIXES = ("__SWIFTBENCH_PASS", "__SWIFT_UNIT_PASS")
MARKER_RE = re.compile(r"__SWIFT(?:BENCH|_UNIT)_PASS(?:_[0-9a-f]*)?__")
REDACTION_TOKEN = "<redacted-pass-marker>"


def new_pass_marker(prefix: str = "__SWIFTBENCH_PASS") -> str:
    """A per-job secret marker. Generated code cannot know it, so printing a fixed marker and exiting early, or
    printing it beside failing tests, no longer counts as a pass."""
    return f"{prefix}_{secrets.token_hex(16)}__"


def code_mentions_marker(code: str) -> bool:
    return any(p in code for p in MARKER_PREFIXES)


def marker_passed(stdout: str, marker: str) -> bool:
    """True only when the marker appears as an exact whole stdout line (no stripping), exactly once."""
    lines = stdout.replace("\r\n", "\n").split("\n")
    return lines.count(marker) == 1 and stdout.count(marker) == 1


def redact_markers(text: str, marker: str | None = None) -> str:
    """Replace the job marker and any repository marker-shaped token in stored diagnostics."""
    if marker:
        text = text.replace(marker, REDACTION_TOKEN)
    return MARKER_RE.sub(REDACTION_TOKEN, text)

SYSTEM_PROMPT = "You are an expert Swift programmer."

SWIFTEVAL_USER_TEMPLATE = (
    "Write Swift code for the following task.\n\n"
    "Task: {query}\n\n"
    "{context_block}"
    "Implement this declaration:\n"
    "```swift\n{entrypoint}\n```\n\n"
    "Return only the complete Swift implementation in a single ```swift code block. "
    "Do not include tests, example usage, or a main function."
)

SWIFTEVAL_CONTEXT_BLOCK = (
    "These declarations already exist. Use them but do not repeat them:\n"
    "```swift\n{context}\n```\n\n"
)

HUMANEVAL_USER_TEMPLATE = (
    "Complete the following Swift function.\n\n"
    "```swift\n{prompt}\n```\n\n"
    "Return only the complete Swift implementation (including the full function "
    "declaration and any needed imports or helpers) in a single ```swift code block. "
    "Do not include tests, assert statements, or example usage."
)

THINK_CLOSED_RE = re.compile(r"<think>.*?</think>", re.S)
SWIFT_FENCE_RE = re.compile(r"```swift[^\n]*\n(.*?)```", re.S | re.I)
ANY_FENCE_RE = re.compile(r"```[^\n]*\n(.*?)```", re.S)
FUNC_DECL_RE = re.compile(r"^\s*(?:public\s+|internal\s+|private\s+)?func\s+([A-Za-z_]\w*)\s*[<(]", re.M)
TYPE_DECL_RE = re.compile(r"^\s*(?:public\s+|indirect\s+)?(enum|struct|class|protocol|typealias)\s+([A-Za-z_]\w*)", re.M)


def load_swifteval(include_apple_only: bool = False) -> dict[str, dict]:
    problems: dict[str, dict] = {}
    with open(SWIFTEVAL_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            pid = int(r["id"])
            if not include_apple_only and pid in APPLE_ONLY_SWIFTEVAL:
                continue
            problems[str(pid)] = r
    return problems


def _load_multipl_e(path: Path) -> dict[str, dict]:
    problems: dict[str, dict] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            problems[str(r["name"])] = r
    return problems


def load_humaneval_swift() -> dict[str, dict]:
    return _load_multipl_e(HUMANEVAL_PATH)


def load_mbpp_swift() -> dict[str, dict]:
    return _load_multipl_e(MBPP_PATH)


def render_swifteval_user(problem: dict) -> str:
    ctx = (
        SWIFTEVAL_CONTEXT_BLOCK.replace("{context}", problem["context"])
        if problem.get("context")
        else ""
    )
    return (
        SWIFTEVAL_USER_TEMPLATE
        .replace("{query}", problem["query"])
        .replace("{context_block}", ctx)
        .replace("{entrypoint}", problem["entrypoint"])
    )


def render_humaneval_user(problem: dict) -> str:
    return HUMANEVAL_USER_TEMPLATE.replace("{prompt}", problem["prompt"].strip())


def export_prompts(out_path: Path, benchmarks: list[str]) -> int:
    rows: list[dict] = []
    if "swifteval" in benchmarks:
        probs = load_swifteval()
        for pid in sorted(probs, key=int):
            rows.append({
                "benchmark": "swifteval",
                "problem_id": pid,
                "system": SYSTEM_PROMPT,
                "user": render_swifteval_user(probs[pid]),
            })
    if "humaneval_swift" in benchmarks:
        probs = load_humaneval_swift()
        for pid in sorted(probs, key=lambda k: int(probs[k]["id"])):
            rows.append({
                "benchmark": "humaneval_swift",
                "problem_id": pid,
                "system": SYSTEM_PROMPT,
                "user": render_humaneval_user(probs[pid]),
            })
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows)


def strip_thinking(text: str, thinking: str) -> tuple[str, str | None]:
    """Return (cleaned_answer, error_status_or_None).

    When thinking == 'on', models may prefill `<think>\\n` in the prompt so only
    `</think>` appears in the completion. Missing `</think>` means unfinished reasoning.
    When thinking == 'off', an unclosed `<think>` indicates a chat-template leak.
    """
    if thinking == "on":
        if "</think>" not in text:
            return "", "thinking_unfinished"
        return text.rsplit("</think>", 1)[1].strip(), None
    cleaned = THINK_CLOSED_RE.sub("", text).strip()
    if "<think>" in cleaned:
        return "", "thinking_leak"
    return cleaned, None


def extract_code(reply: str) -> str:
    """Extract the first ```swift block, else first fenced block, else raw text."""
    m = SWIFT_FENCE_RE.search(reply) or ANY_FENCE_RE.search(reply)
    return m.group(1).strip() if m else reply.strip()


def assemble_swifteval(problem: dict, code: str, *, marker: str = PASS_MARKER) -> str:
    shim = SHIM_PATH.read_text(encoding="utf-8")
    parts = [
        "import Foundation\n"
        "#if canImport(FoundationXML)\nimport FoundationXML\n#endif\n"
        "#if canImport(FoundationNetworking)\nimport FoundationNetworking\n#endif"
    ]
    if problem.get("context"):
        parts.append(problem["context"])
    parts.extend([
        code,
        shim,
        "func __swiftevalTests() async throws {\n" + problem["tests"] + "\n}",
        'do { try await __swiftevalTests() } catch { __swiftevalFail("uncaught error \\(error)", "", 0) }',
        f'if __swiftevalFailures == 0 {{ print("\\n{marker}") }} else {{ print("failures: \\(__swiftevalFailures)") }}',
    ])
    return "\n\n".join(parts) + "\n"


def _split_humaneval_preamble(prompt: str) -> tuple[str, str | None]:
    """Return (preamble_before_target_func, target_func_name)."""
    matches = list(FUNC_DECL_RE.finditer(prompt))
    if not matches:
        return "", None
    last = matches[-1]
    target_name = last.group(1)
    # Walk backward over contiguous `///` doc comments directly above target func.
    before = prompt[: last.start()]
    lines = before.splitlines()
    while lines and (lines[-1].strip() == "" or lines[-1].lstrip().startswith("///")):
        lines.pop()
    preamble = "\n".join(lines).strip()
    return preamble, target_name


def _has_func(code: str, func_name: str) -> bool:
    return bool(re.search(rf"\bfunc\s+{re.escape(func_name)}\s*[<(]", code))


def assemble_humaneval_swift(problem: dict, code: str, *, marker: str = PASS_MARKER) -> str:
    prompt = problem["prompt"]
    tests = problem["tests"]
    preamble, target_name = _split_humaneval_preamble(prompt)

    # MultiPL-E `tests` begins with `}\n` to close the function opened in `prompt`.
    stripped_tests = tests.lstrip()
    if stripped_tests.startswith("}"):
        tests_no_brace = stripped_tests[1:].lstrip("\n")
    else:
        tests_no_brace = tests

    parts: list[str] = []
    if "import Foundation" not in code and "import Foundation" not in preamble:
        parts.append("import Foundation")

    if target_name and _has_func(code, target_name):
        # Instruct model returned a full function declaration.
        # Keep any helper declarations from preamble that the model did not redefine.
        if preamble:
            declared = {m.group(2) for m in TYPE_DECL_RE.finditer(code)}
            declared |= {m.group(1) for m in FUNC_DECL_RE.finditer(code)}
            preamble_symbols = {m.group(2) for m in TYPE_DECL_RE.finditer(preamble)}
            preamble_symbols |= {m.group(1) for m in FUNC_DECL_RE.finditer(preamble)}
            if preamble_symbols:
                if not preamble_symbols.issubset(declared):
                    parts.append(preamble)
            elif preamble.strip() not in code:
                parts.append(preamble)
        parts.append(code)
        parts.append(tests_no_brace)
    else:
        # Completion-style body only: splice into MultiPL-E's original prompt + tests.
        parts.append(prompt + code + "\n" + tests)

    parts.append(f'print("\\n{marker}")')
    return "\n\n".join(parts) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Export Swift benchmark prompts for Colab generation.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    exp = sub.add_parser("export", help="Export prompts JSONL.")
    exp.add_argument(
        "--out",
        type=Path,
        default=REPO / "data/eval/baseline_prompts.jsonl",
        help="Output JSONL path.",
    )
    exp.add_argument(
        "--benchmarks",
        nargs="+",
        default=["swifteval", "humaneval_swift"],
        choices=["swifteval", "humaneval_swift"],
    )
    args = ap.parse_args()
    if args.cmd == "export":
        n = export_prompts(args.out, args.benchmarks)
        print(f"Exported {n} prompts to {args.out}")


if __name__ == "__main__":
    main()
