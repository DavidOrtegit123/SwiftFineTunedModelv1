"""Unit tests for held-out benchmark deduplication."""

from __future__ import annotations

import unittest

from data_gen.dedup import HeldOutDedup
from eval.benchmarks import load_humaneval_swift, load_swifteval, render_humaneval_user, render_swifteval_user


class TestHeldOutDedup(unittest.TestCase):
    def setUp(self) -> None:
        self.dedup = HeldOutDedup()

    def test_catches_all_swifteval_prompts(self) -> None:
        for pid, prob in load_swifteval(include_apple_only=True).items():
            rendered = render_swifteval_user(prob)
            contaminated, reason = self.dedup.check(rendered)
            self.assertTrue(contaminated, msg=f"Missed swifteval {pid}")
            self.assertTrue(reason)

    def test_catches_all_humaneval_prompts(self) -> None:
        for pid, prob in load_humaneval_swift().items():
            rendered = render_humaneval_user(prob)
            contaminated, reason = self.dedup.check(rendered)
            self.assertTrue(contaminated, msg=f"Missed humaneval {pid}")
            self.assertTrue(reason)

    def test_allows_clean_unrelated_swift_tasks(self) -> None:
        clean_cases = [
            (
                "Implement a generic RingBuffer<Element> in Swift with fixed capacity, enqueue, dequeue, and count.",
                "struct RingBuffer<Element> { private var buf: [Element?]; mutating func enqueue(_ x: Element) {} }",
            ),
            (
                "Write a Swift function `topologicalSort(vertices: Int, edges: [(Int, Int)]) -> [Int]?` using Kahn's algorithm.",
                "func topologicalSort(vertices: Int, edges: [(Int, Int)]) -> [Int]? { return [] }",
            ),
            (
                "Implement a Swift function `levenshteinDistance(_ a: String, _ b: String) -> Int` using dynamic programming.",
                "func levenshteinDistance(_ a: String, _ b: String) -> Int { return 0 }",
            ),
        ]
        for prompt, code in clean_cases:
            contaminated, reason = self.dedup.check(prompt, code)
            self.assertFalse(contaminated, msg=f"False positive ({reason}) on: {prompt}")


if __name__ == "__main__":
    unittest.main()
