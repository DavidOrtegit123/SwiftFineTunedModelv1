"""Unit tests for Round 3 DeepSeek client safety gates and 5-section synthesis parser."""

from __future__ import annotations

import datetime as dt
import unittest

from data_gen.deepseek_client import estimate_cost_usd, is_off_peak_utc
from data_gen.round3_deepseek_synth import build_curriculum, parse_five_sections


class TestDeepSeekSafetyGates(unittest.TestCase):
    def test_off_peak_weekday_windows_and_margin(self) -> None:
        # Thursday 2026-12-10
        def utc(h: int, m: int) -> dt.datetime:
            return dt.datetime(2026, 12, 10, h, m, tzinfo=dt.timezone.utc)

        # Before peak 1 (01:00-04:00) with 5-min margin -> 00:54 ok, 00:55 blocked
        self.assertTrue(is_off_peak_utc(utc(0, 54))[0])
        self.assertFalse(is_off_peak_utc(utc(0, 55))[0])
        self.assertFalse(is_off_peak_utc(utc(2, 30))[0])
        self.assertFalse(is_off_peak_utc(utc(4, 4))[0])
        self.assertTrue(is_off_peak_utc(utc(4, 5))[0])

        # Between peak 1 and peak 2 (04:05-05:54)
        self.assertTrue(is_off_peak_utc(utc(5, 0))[0])
        self.assertFalse(is_off_peak_utc(utc(5, 55))[0])
        self.assertFalse(is_off_peak_utc(utc(8, 15))[0])
        self.assertFalse(is_off_peak_utc(utc(10, 4))[0])
        self.assertTrue(is_off_peak_utc(utc(10, 5))[0])
        self.assertTrue(is_off_peak_utc(utc(16, 35))[0])

    def test_weekend_always_off_peak(self) -> None:
        # Saturday 2026-12-12 02:30 UTC and Sunday 2026-12-13 08:00 UTC
        sat = dt.datetime(2026, 12, 12, 2, 30, tzinfo=dt.timezone.utc)
        sun = dt.datetime(2026, 12, 13, 8, 0, tzinfo=dt.timezone.utc)
        self.assertTrue(is_off_peak_utc(sat)[0])
        self.assertTrue(is_off_peak_utc(sun)[0])

    def test_cost_estimation(self) -> None:
        c = estimate_cost_usd("deepseek-v4-pro", 500_000, 500_000, 1_000_000)
        self.assertAlmostEqual(c, 0.011 + 0.33 + 1.98, places=6)
        c2 = estimate_cost_usd("deepseek-flash", 1_000_000, 0, 1_000_000)
        self.assertAlmostEqual(c2, 0.003 + 0.60, places=6)


class TestRound3ParserAndCurriculum(unittest.TestCase):
    def test_valid_context_unit_and_redecl_guard(self) -> None:
        good = """
===TASK===
Implement a fixed-capacity counter conforming to StepPolicy that throws CounterError when full.
===CONTEXT===
```swift
enum CounterError: Error, Equatable { case overflow }
protocol StepPolicy {
    var limit: Int { get }
    mutating func step() throws -> Int
}
```
===ENTRYPOINT===
```swift
struct BoundedStepCounter: StepPolicy
```
===SOLUTION===
```swift
struct BoundedStepCounter: StepPolicy {
    let limit: Int
    private var count = 0
    mutating func step() throws -> Int {
        guard count < limit else { throw CounterError.overflow }
        count += 1
        return count
    }
}
```
===TESTS===
```swift
var c = BoundedStepCounter(limit: 2)
assert((try? c.step()) == 1)
assert((try? c.step()) == 2)
var threw = false
do { _ = try c.step() } catch CounterError.overflow { threw = true } catch {}
assert(threw)
var z = BoundedStepCounter(limit: 0)
assert((try? z.step()) == nil)
assert(z.limit == 0)
```
"""
        parsed = parse_five_sections(good, require_context=True)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        task, ctx, entry, sol, tests = parsed
        self.assertIn("protocol StepPolicy", ctx)
        self.assertIn("struct BoundedStepCounter", sol)
        self.assertGreaterEqual(tests.count("assert("), 5)

        # Redeclaring StepPolicy in solution must be rejected!
        bad_redecl = good.replace(
            "struct BoundedStepCounter: StepPolicy {",
            "protocol StepPolicy { var limit: Int { get } }\nstruct BoundedStepCounter: StepPolicy {",
        )
        self.assertIsNone(parse_five_sections(bad_redecl, require_context=True))

        # Trivial assert(true) must be rejected!
        bad_trivial = good.replace("assert(z.limit == 0)", "assert(true)")
        self.assertIsNone(parse_five_sections(bad_trivial, require_context=True))

    def test_valid_algo_unit(self) -> None:
        good = """
===TASK===
Return the sum of unique elements in an integer array, returning 0 for an empty array.
===CONTEXT===
NONE
===ENTRYPOINT===
```swift
func sumUnique(_ nums: [Int]) -> Int
```
===SOLUTION===
```swift
func sumUnique(_ nums: [Int]) -> Int {
    var freq: [Int: Int] = [:]
    for n in nums { freq[n, default: 0] += 1 }
    return freq.reduce(0) { $0 + ($1.value == 1 ? $1.key : 0) }
}
```
===TESTS===
```swift
assert(sumUnique([]) == 0)
assert(sumUnique([5]) == 5)
assert(sumUnique([1, 2, 3, 2]) == 4)
assert(sumUnique([1, 1, 1]) == 0)
assert(sumUnique([-2, -2, 3, -4]) == -1)
assert(sumUnique([0, 0, 10]) == 10)
```
"""
        parsed = parse_five_sections(good, require_context=False)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed[1], "")

    def test_curriculum_interleaved_and_unique(self) -> None:
        specs = build_curriculum(20, 20, seed=42)
        self.assertEqual(len(specs), 40)
        self.assertEqual(len({s.seed_id for s in specs}), 40)
        self.assertEqual(specs[0].track, "context_unit")
        self.assertEqual(specs[1].track, "algo_unit")


if __name__ == "__main__":
    unittest.main()
