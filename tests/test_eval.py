"""Unit tests for prompt export, code extraction, Swift assembly, and notebook validity."""

from __future__ import annotations

import ast
import json
import sys
import unittest
from pathlib import Path

from eval.sandbox import LocalCompilePool, run_binary_local

from eval.benchmarks import (
    PASS_MARKER,
    _split_humaneval_preamble,
    assemble_humaneval_swift,
    assemble_swifteval,
    extract_code,
    load_humaneval_swift,
    load_swifteval,
    strip_thinking,
)
from eval.score import classify_compile_error, pass_at_k, wilson

REPO = Path(__file__).resolve().parents[1]


class TestEvalHarness(unittest.TestCase):
    def test_dataset_counts_and_prompts(self) -> None:
        se = load_swifteval()
        he = load_humaneval_swift()
        self.assertEqual(len(se), 25)
        self.assertEqual(len(he), 158)

        exported = [
            json.loads(line)
            for line in (REPO / "data/eval/baseline_prompts.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(len(exported), 183)

    def test_strip_thinking(self) -> None:
        ans, err = strip_thinking("reasoning...</think>\n```swift\nfunc f() {}\n```", "on")
        self.assertIsNone(err)
        self.assertIn("func f()", ans)

        _, err = strip_thinking("still thinking without closing tag", "on")
        self.assertEqual(err, "thinking_unfinished")

        ans, err = strip_thinking("```swift\nfunc f() {}\n```", "off")
        self.assertIsNone(err)
        self.assertIn("func f()", ans)

        _, err = strip_thinking("<think>\nleaked thinking without closing", "off")
        self.assertEqual(err, "thinking_leak")

    def test_extract_code(self) -> None:
        raw = "Here you go:\n```swift\nfunc add(_ a: Int, _ b: Int) -> Int { a + b }\n```\nDone."
        self.assertEqual(extract_code(raw), "func add(_ a: Int, _ b: Int) -> Int { a + b }")

    def test_assemble_all_swifteval_and_humaneval(self) -> None:
        for pid, prob in load_swifteval().items():
            src = assemble_swifteval(prob, "// stub")
            self.assertIn(PASS_MARKER, src, msg=f"swifteval {pid}")
            self.assertIn("__swiftevalTests", src, msg=f"swifteval {pid}")

        preambles_found = 0
        for pid, prob in load_humaneval_swift().items():
            preamble, target_name = _split_humaneval_preamble(prob["prompt"])
            self.assertIsNotNone(target_name, msg=f"missing func name in {pid}")
            if preamble:
                preambles_found += 1
            # Test full-function instruct style
            full_code = f"func {target_name}() {{}}"
            src_full = assemble_humaneval_swift(prob, full_code)
            self.assertIn(PASS_MARKER, src_full, msg=f"humaneval full {pid}")
            self.assertFalse(src_full.lstrip().startswith("}"), msg=f"leading brace in {pid}")
            # Test body-only completion style
            src_body = assemble_humaneval_swift(prob, "    fatalError()")
            self.assertIn(PASS_MARKER, src_body, msg=f"humaneval body {pid}")

        # Verify MultiPL-E problems with helper preambles (extension / enum) are preserved
        self.assertEqual(preambles_found, 3)
        he = load_humaneval_swift()
        src_103 = assemble_humaneval_swift(he["HumanEval_103_rounded_avg"], "func rounded_avg(n: Int, m: Int) -> Result<String, Int> { .failure(0) }")
        self.assertIn("extension Int: Error {}", src_103)
        src_137 = assemble_humaneval_swift(he["HumanEval_137_compare_one"], "func compare_one(a: Value, b: Value) -> Value? { nil }")
        self.assertIn("enum Value:", src_137)

    def test_metrics_and_error_classifier(self) -> None:
        self.assertAlmostEqual(pass_at_k(5, 1, 1), 0.2)
        self.assertAlmostEqual(pass_at_k(5, 1, 5), 1.0)
        lo, hi = wilson(50, 100)
        self.assertLess(lo, 0.5)
        self.assertGreater(hi, 0.5)
        self.assertEqual(classify_compile_error("error: cannot subscript a value of type 'String' with an argument of type 'Int'"), "string_index")
        self.assertEqual(classify_compile_error("error: value of optional type 'Int?' must be unwrapped"), "optional_unwrap")
        self.assertEqual(classify_compile_error("error: type 'Foo' does not conform to protocol 'Bar'"), "protocol_conformance")

    def test_colab_backend_blocked_on_macos(self) -> None:
        if sys.platform != "linux":
            with self.assertRaises(RuntimeError):
                LocalCompilePool(workers=1)
            with self.assertRaises(RuntimeError):
                run_binary_local(Path("/tmp"))

    def test_notebook_valid_json_and_python(self) -> None:
        nb_path = REPO / "notebooks/01_baseline_sweep.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertGreaterEqual(len(code_cells), 4)
        for idx, cell in enumerate(code_cells):
            lines = [
                line for line in "".join(cell["source"]).splitlines()
                if not line.lstrip().startswith("!")
            ]
            ast.parse("\n".join(lines), filename=f"cell_{idx}.py")


if __name__ == "__main__":
    unittest.main()
