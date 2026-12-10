"""Unit tests for Phase 1 task parsing and Swift unit-test assembly."""

from __future__ import annotations

import unittest

from scripts.augment_context_splits import extract_context_split
from scripts.colab_phase1_data import UNIT_PASS_MARKER, assemble_unit_test_swift, parse_synthesized_task
from scripts.colab_round2_data import has_redeclaration, parse_stage1_design


class TestPhase1Parser(unittest.TestCase):
    def test_parse_three_section_task(self) -> None:
        raw = """
===PROMPT===
Implement a Swift function `func reverseWords(_ s: String) -> String` that reverses word order.
Return only the complete Swift implementation in a single ```swift code block.
===SOLUTION===
```swift
func reverseWords(_ s: String) -> String {
    s.split(separator: " ").reversed().joined(separator: " ")
}
```
===TESTS===
```swift
assert(reverseWords("hello world") == "world hello")
assert(reverseWords("a b c") == "c b a")
assert(reverseWords("") == "")
```
"""
        parsed = parse_synthesized_task(raw)
        self.assertIsNotNone(parsed)
        pr, ctx, sol, ts = parsed
        self.assertEqual(ctx, "")
        self.assertIn("func reverseWords", sol)
        self.assertEqual(ts.count("assert("), 3)
        full = assemble_unit_test_swift(sol, ts, context=ctx)
        self.assertIn("import Foundation", full)
        self.assertIn(UNIT_PASS_MARKER, full)

    def test_parse_four_section_with_context(self) -> None:
        raw = """
===PROMPT===
Implement a generic `Box<T>` conforming to `ContainerProtocol`.
Return only the complete Swift implementation in a single ```swift code block.
===CONTEXT===
```swift
protocol ContainerProtocol {
    associatedtype Item
    var count: Int { get }
}
```
===SOLUTION===
```swift
struct Box<T>: ContainerProtocol {
    var items: [T] = []
    var count: Int { items.count }
}
```
===TESTS===
```swift
let b = Box(items: [1, 2, 3])
assert(b.count == 3)
assert(Box<String>().count == 0)
assert(Box(items: ["a"]).count == 1)
```
"""
        parsed = parse_synthesized_task(raw)
        self.assertIsNotNone(parsed)
        pr, ctx, sol, ts = parsed
        self.assertIn("protocol ContainerProtocol", ctx)
        self.assertNotIn("protocol ContainerProtocol", sol)
        full = assemble_unit_test_swift(sol, ts, context=ctx)
        self.assertIn("protocol ContainerProtocol", full)
        self.assertIn("struct Box<T>", full)
        self.assertIn(UNIT_PASS_MARKER, full)

    def test_round2_redeclaration_guard_and_parser(self) -> None:
        ctx = "protocol RingProtocol {\n    associatedtype Item\n    var count: Int { get }\n}\n"
        bad_sol = "protocol RingProtocol { associatedtype Item }\nstruct Ring<T>: RingProtocol { var count: Int { 0 } }"
        good_sol = "struct Ring<T>: RingProtocol {\n    var items: [T] = []\n    var count: Int { items.count }\n}"
        self.assertTrue(has_redeclaration(ctx, bad_sol))
        self.assertFalse(has_redeclaration(ctx, good_sol))

        raw = f"""
===TASK===
Implement a generic fixed-capacity ring buffer conforming to RingProtocol.
===CONTEXT===
```swift
{ctx}
```
===ENTRYPOINT===
```swift
struct Ring<T>: RingProtocol
```
===SOLUTION===
```swift
{good_sol}
```
"""
        parsed = parse_stage1_design(raw)
        self.assertIsNotNone(parsed)
        task, p_ctx, entry, sol = parsed
        self.assertIn("RingProtocol", p_ctx)
        self.assertNotIn("protocol RingProtocol", sol)

    def test_deterministic_context_splitter(self) -> None:
        code = """import Foundation

protocol QueueProtocol {
    associatedtype Element
    mutating func enqueue(_ item: Element)
}

struct SimpleQueue<T>: QueueProtocol {
    var storage: [T] = []
    mutating func enqueue(_ item: T) {
        storage.append(item)
    }
}
"""
        res = extract_context_split("Implement a generic FIFO queue in Swift.", code)
        self.assertIsNotNone(res)
        task, ctx, entry, sol = res
        self.assertIn("protocol QueueProtocol", ctx)
        self.assertNotIn("protocol QueueProtocol", sol)
        self.assertEqual(entry, "struct SimpleQueue<T>: QueueProtocol")
        self.assertIn("mutating func enqueue", sol)


if __name__ == "__main__":
    unittest.main()
