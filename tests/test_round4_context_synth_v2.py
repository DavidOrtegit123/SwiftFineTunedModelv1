"""Offline tests for data_gen.round4_context_synth_v2 (fake chat + fake executor), plus one opt-in real Docker
end-to-end fixture (`R4_DOCKER_SMOKE=1`). The Swift fixture below is test-only data and never training data."""
from __future__ import annotations

import json
import os
from pathlib import Path

import shutil
import tempfile
import unittest

from data_gen import deepseek_client as api
from data_gen import round4_context_synth_v2 as S
from data_gen import round4_dataset_builder as builder

CONTEXT = """/// A bin that holds at most `capacity` items.
protocol Container {
    associatedtype Item
    var capacity: Int { get }
    var items: [Item] { get set }
}

enum BinError: Error, Equatable {
    case full(capacity: Int)
    case empty
}

struct Bin<Item>: Container {
    let capacity: Int
    var items: [Item] = []
}"""
HEADER = "func moveItem<C: Container>(from source: inout C, to destination: inout C) throws -> C.Item"
SOLUTION = """func moveItem<C: Container>(from source: inout C, to destination: inout C) throws -> C.Item {
    // A full destination wins over an empty source.
    guard destination.items.count < destination.capacity else {
        throw BinError.full(capacity: destination.capacity)
    }
    guard let item = source.items.popLast() else { throw BinError.empty }
    destination.items.append(item)
    return item
}"""
TESTS = """var a = Bin<String>(capacity: 3, items: ["x", "y"])
var b = Bin<String>(capacity: 2)
assert((try? moveItem(from: &a, to: &b)) == "y")
assert(a.items == ["x"] && b.items == ["y"])
var full = Bin<String>(capacity: 1, items: ["z"])
do { _ = try moveItem(from: &a, to: &full); assert(false) } catch { assert((error as? BinError) == .full(capacity: 1)) }
assert(a.items == ["x"])
var empty = Bin<String>(capacity: 2)
do { _ = try moveItem(from: &empty, to: &b); assert(false) } catch { assert((error as? BinError) == .empty) }
var tiny = Bin<String>(capacity: 0)
do { _ = try moveItem(from: &empty, to: &tiny); assert(false) } catch { assert((error as? BinError) == .full(capacity: 0)) }"""
WRONG = """func moveItem<C: Container>(from source: inout C, to destination: inout C) throws -> C.Item {
    guard let item = source.items.popLast() else { throw BinError.empty }  // BUG: wrong precedence
    guard destination.items.count < destination.capacity else { throw BinError.full(capacity: destination.capacity) }
    destination.items.append(item)
    return item
}"""
TASK = ("Move the last item of `source` to the end of `destination` and return it. If `destination` already holds "
        "`capacity` items, throw `BinError.full(capacity:)` with the destination's capacity; this check comes first, "
        "even when the source is empty. Otherwise, if `source` is empty, throw `BinError.empty`. On error neither "
        "container changes.")
BLIND_SOLUTION = """func moveItem<C: Container>(from source: inout C, to destination: inout C) throws -> C.Item {
    if destination.items.count >= destination.capacity {
        throw BinError.full(capacity: destination.capacity)
    }
    if source.items.isEmpty { throw BinError.empty }
    let item = source.items.removeLast()
    destination.items.append(item)
    return item
}"""
BLIND_TESTS = """var s = Bin<Int>(capacity: 5, items: [1, 2, 3])
var d = Bin<Int>(capacity: 5)
let moved = try! moveItem(from: &s, to: &d)
assert(moved == 3)
assert(s.items == [1, 2] && d.items == [3])
var e = Bin<Int>(capacity: 5)
assert((try? moveItem(from: &e, to: &d)) == nil)
assert(e.items.isEmpty && d.items == [3])"""


def fence(code: str) -> str:
    return f"```swift\n{code}\n```"


def author_reply(**override) -> str:
    sec = {"TASK": TASK, "CONTEXT": fence(CONTEXT), "HEADER": fence(HEADER), "SOLUTION": fence(SOLUTION),
           "TESTS": fence(TESTS), "WRONG": fence(WRONG)}
    sec.update(override)
    return "Here is the task.\n\n" + "\n\n".join(f"### {k}\n{v}" for k, v in sec.items() if v is not None)


def blind_reply(solution: str = BLIND_SOLUTION, tests: str = BLIND_TESTS) -> str:
    return f"### SOLUTION\n{fence(solution)}\n\n### TESTS\n{fence(tests)}\n"


class FakeChat:
    def __init__(self, author=None, blind=None, raise_on=None):
        self.author, self.blind = author or author_reply(), blind or blind_reply()
        self.raise_on = raise_on or {}
        self.calls: list[dict] = []

    def __call__(self, *, model, messages, max_tokens, temperature, role, seed_id, root_id, retries):
        assert retries == 1
        self.calls.append({"role": role, "messages": messages})
        if role in self.raise_on:
            raise self.raise_on[role]
        return (self.author if role == "author" else self.blind), {"cost_usd": 0.001, "completion_tokens": 10}


class FakeExecutor:
    """Pass unless the assembled source contains a failure trigger. Mirrors the marker wiring of the real one."""

    def __init__(self, fail_if=("BUG", 'fatalError("unimplemented")'), compile_error_if=("COMPILE_ERR",)):
        self.fail_if, self.compile_error_if = fail_if, compile_error_if
        self.sources: list[tuple[str, int]] = []

    def execute(self, source: str, marker: str, runs: int) -> str:
        assert source.count(marker) == 1 and source.rstrip().endswith(f'print("\\n{marker}")')
        self.sources.append((source, runs))
        if any(t in source for t in self.compile_error_if):
            return "compile_error"
        return "fail" if any(t in source for t in self.fail_if) else "pass"


def attempt(chat=None, executor=None):
    return S.run_attempt(S.slot(0), "r4syn2_t_000", chat=chat or FakeChat(), executor=executor or FakeExecutor(),
                         model="deepseek-flash")


# ---------------------------------------------------------------- extraction and prompts

def cfg(tmp: Path, count=5, workers=2, **kw):
    return S.RunConfig(tmp / "out", count, workers=workers, tag="t", **kw)


def read(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


class TempDirCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)


class ExtractionAndPrompts(unittest.TestCase):
    def test_split_sections_extracts_fences_and_prose_with_full_swift_features(self):
        sec = S.split_sections(author_reply())
        self.assertEqual(sec, {"TASK": TASK, "CONTEXT": CONTEXT, "HEADER": HEADER, "SOLUTION": SOLUTION,
                               "TESTS": TESTS, "WRONG": WRONG})
        # comments, string literals, generics, associatedtype, throws and inout survive untouched
        self.assertIn("/// A bin", sec["CONTEXT"])
        self.assertIn("associatedtype", sec["CONTEXT"])
        self.assertIn('"x"', sec["TESTS"])
        self.assertIsNone(S.validate_author(sec))

    def test_split_sections_tolerates_colons_and_keeps_first_occurrence(self):
        sec = S.split_sections("## TASK:\nfirst\n### TASK\nsecond\n#### TESTS\n```\nassert(true)\n```\n")
        self.assertEqual((sec["TASK"], sec["TESTS"]), ("first", "assert(true)"))

    def test_validate_author_rejections(self):
        cases = [({"HEADER": None}, "missing_header"),
                 ({"HEADER": fence(SOLUTION)}, "bad_header"),
                 ({"CONTEXT": fence(CONTEXT + "\n" + SOLUTION)}, "context_defines_target"),
                 ({"TESTS": fence("let x = 1")}, "tests_without_assert"),
                 ({"TESTS": fence(TESTS + '\nprint("__SWIFT_UNIT_PASS__")')}, "marker_mention")]
        for override, reason in cases:
            with self.subTest(reason=reason):
                self.assertEqual(S.validate_author(S.split_sections(author_reply(**override))), reason)

    def test_blind_prompt_sees_only_task_context_and_header(self):
        chat = FakeChat()
        self.assertEqual(attempt(chat).status, "verified")
        blind = [c for c in chat.calls if c["role"] == "blind"]
        self.assertEqual(len(blind), 1)
        text = "\n".join(m["content"] for m in blind[0]["messages"])
        self.assertIn(TASK, text)
        self.assertIn(CONTEXT, text)
        self.assertIn(HEADER, text)
        for secret in ("popLast", "A full destination wins", "Bin<String>(capacity: 3", "BUG"):
            self.assertNotIn(secret, text)

    def test_stub_is_header_with_fatal_error_body(self):
        stub = S.stub_for(HEADER)
        self.assertTrue(stub.startswith(HEADER + " {"))
        self.assertIn('fatalError("unimplemented")', stub)


class VerificationWiring(unittest.TestCase):
    def test_attempt_happy_path_runs_all_checks_with_fresh_markers(self):
        ex = FakeExecutor()
        att = attempt(executor=ex)
        self.assertEqual(att.status, "verified")
        self.assertEqual(att.checks, {"author": "pass", "stub": "fail", "wrong": "fail", "blind_own": "pass",
                                      "author_on_blind_tests": "pass", "blind_on_author_tests": "pass"})
        self.assertEqual([r for _, r in ex.sources], [2, 1, 1, 2, 1, 1])
        src = {name: s for name, (s, _) in zip(att.checks, ex.sources)}  # cross-checks really swap solutions
        self.assertIn("removeLast", src["blind_on_author_tests"])
        self.assertIn("Bin<String>(capacity: 3", src["blind_on_author_tests"])
        self.assertIn("popLast", src["author_on_blind_tests"])
        self.assertIn("let moved", src["author_on_blind_tests"])

    def test_attempt_rejections(self):
        cases = [
            (FakeChat(author_reply(SOLUTION=fence(SOLUTION + "\n// COMPILE_ERR"))), FakeExecutor(),
             "reject_author_compile_error"),
            (FakeChat(author_reply(WRONG=fence("COMPILE_ERR"))), FakeExecutor(), "reject_wrong_compile_error"),
            (FakeChat(), FakeExecutor(fail_if=("BUG",)), "reject_stub_pass"),
            (FakeChat(), FakeExecutor(fail_if=('fatalError("unimplemented")',)), "reject_wrong_passes"),
            (FakeChat(blind=blind_reply(BLIND_SOLUTION + "\n// BUG")), FakeExecutor(), "reject_blind_own_fail"),
            (FakeChat(blind=blind_reply(tests=BLIND_TESTS + "\n// BUG")), FakeExecutor(), "reject_blind_own_fail"),
            (FakeChat(blind=blind_reply(solution="func other() {}")), FakeExecutor(), "reject_blind_missing_target"),
        ]
        for chat, ex, status in cases:
            with self.subTest(status=status):
                self.assertEqual(attempt(chat, ex).status, status)

    def test_cross_check_failure_when_author_solution_fails_blind_tests(self):
        class CrossFail(FakeExecutor):
            def execute(self, source, marker, runs):
                res = super().execute(source, marker, runs)
                return "fail" if "popLast" in source and "let moved" in source else res
        self.assertEqual(attempt(executor=CrossFail()).status, "reject_author_on_blind_tests_fail")

    def test_missing_wrong_section_is_allowed(self):
        att = attempt(FakeChat(author_reply(WRONG=None)))
        self.assertEqual(att.status, "verified")
        self.assertNotIn("wrong", att.checks)

    def test_api_error_keeps_author_call_and_flags_stop(self):
        att = attempt(FakeChat(raise_on={"blind": api.BudgetExceededError("cap")}))
        self.assertEqual((att.status, att.stop, [c["role"] for c in att.calls]), ("budget", True, ["author"]))
        att = attempt(FakeChat(raise_on={"author": RuntimeError("HTTP 500")}))
        self.assertEqual((att.status, att.stop), ("error_RuntimeError", True))


class RowsAndRunLoop(TempDirCase):
    def test_rows_match_builder_schema_and_marker_readiness(self):
        sec = S.split_sections(author_reply())
        sft, rl = S.make_rows("r4syn2_t_000", S.slot(0), sec, model="deepseek-flash", train_only=True)
        self.assertEqual(builder.check_schema([sft], [rl]), [])
        self.assertEqual(builder.rl_marker_violations([rl]), [])
        self.assertEqual((sft["train_only"], sft["holdout_eligible"], rl["kind"]), (True, False, "unit_assert"))
        self.assertEqual(sft["family_id"], "fam_r4syn2_t_000")
        self.assertEqual(rl["family_id"], sft["family_id"])
        self.assertEqual(sft["user"], rl["user"])
        for part in (HEADER, CONTEXT, TASK):
            self.assertIn(part, sft["user"])
        self.assertIn(SOLUTION, sft["assistant"])
        self.assertNotIn("popLast", sft["user"])
        self.assertEqual(rl["tests"], TESTS)
        _, rl2 = S.make_rows("x", S.slot(0), sec, model="deepseek-flash", train_only=False)
        self.assertEqual((rl2["train_only"], rl2["holdout_eligible"]), (False, True))

    def test_run_retains_screened_rows_and_stops_at_count(self):
        accepted, seen = [], iter(range(100))
        screen = lambda s, r: ["detector v2 restriction needs_review"] if next(seen) == 1 else []  # noqa: E731
        summary = S.run(cfg(self.tmp), chat=FakeChat(), executor=FakeExecutor(), screen=screen,
                        accept=lambda s, r: accepted.append(s["id"]))
        out = self.tmp / "out"
        self.assertEqual((summary["attempts"], summary["retained"], summary["stop_reason"]), (5, 4, "count"))
        self.assertEqual(summary["statuses"], {"reject_screen": 1, "retained": 4})
        sft, rl, att = read(out / "sft.jsonl"), read(out / "rl.jsonl"), read(out / "attempts.jsonl")
        self.assertEqual([r["id"] for r in sft], summary["retained_ids"])
        self.assertEqual([r["id"] for r in rl], accepted)
        self.assertEqual(accepted, summary["retained_ids"])
        self.assertEqual([a["index"] for a in att], [0, 1, 2, 3, 4])
        self.assertEqual(att[1]["status"], "reject_screen")
        self.assertEqual(builder.check_schema(sft, rl), [])

    def test_run_stops_after_ten_consecutive_empty_attempts(self):
        summary = S.run(cfg(self.tmp, count=30, workers=4), chat=FakeChat(author_reply(HEADER=None)),
                        executor=FakeExecutor(), screen=lambda s, r: [])
        self.assertEqual((summary["stop_reason"], summary["retained"]), ("no_yield", 0))
        self.assertEqual(summary["attempts"], 10)

    def test_uncertain_failure_blocks_further_dispatch(self):
        chat = FakeChat(raise_on={"author": RuntimeError("HTTP 500")})
        summary = S.run(cfg(self.tmp, count=12, workers=4), chat=chat, executor=FakeExecutor(),
                        screen=lambda s, r: [])
        self.assertEqual(summary["stop_reason"], "error_RuntimeError")
        self.assertEqual(len(chat.calls), 1)

    def test_run_stops_on_budget_error_and_before_unaffordable_dispatch(self):
        chat = FakeChat(raise_on={"author": api.BudgetExceededError("cap")})
        summary = S.run(cfg(self.tmp, count=10, workers=3), chat=chat, executor=FakeExecutor(),
                        screen=lambda s, r: [])
        self.assertEqual((summary["stop_reason"], summary["attempts"]), ("budget", 3))
        summary = S.run(cfg(self.tmp / "b", count=10, workers=3), chat=FakeChat(), executor=FakeExecutor(),
                        screen=lambda s, r: [], can_afford=lambda m, pending: pending < 1)
        self.assertEqual((summary["stop_reason"], summary["attempts"], summary["retained"]), ("budget", 1, 1))

    def test_off_peak_violation_stops_run(self):
        chat = FakeChat(raise_on={"author": api.OffPeakViolationError("peak")})
        summary = S.run(cfg(self.tmp, count=10, workers=1), chat=chat, executor=FakeExecutor(),
                        screen=lambda s, r: [])
        self.assertEqual((summary["stop_reason"], summary["attempts"]), ("off_peak", 1))

    def test_topic_filter_and_plan_are_deterministic(self):
        specs = S.plan(cfg(self.tmp, count=4, topics=("errors", "generics")))
        self.assertEqual([s["topic"] for s in specs], ["generics", "errors", "generics", "errors"])
        self.assertEqual(specs, S.plan(cfg(self.tmp, count=4, topics=("errors", "generics"))))
        self.assertGreater(len({s["domain"] for s in S.plan(cfg(self.tmp, count=50))}), 20)

    def test_out_dir_guard(self):
        busy = S.OUT_ROOT / f"_unittest_busy_{os.getpid()}"
        busy.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, busy, True)
        (busy / "existing.json").write_text("{}")
        for bad in (self.tmp / "elsewhere", S.ROOT / "data/eval/synth_v2",
                    busy):  # last: non-empty existing dir, no resume
            with self.subTest(bad=str(bad)), self.assertRaises(SystemExit):
                S.check_out_dir(bad)
        S.check_out_dir(S.OUT_ROOT / "synth_v2_does_not_exist_yet")

    def test_dry_run_cli_is_zero_cost(self):
        out = S.OUT_ROOT / f"_unittest_dry_{os.getpid()}"
        self.addCleanup(shutil.rmtree, out, True)
        orig = api.load_api_key
        api.load_api_key = lambda: self.fail("dry run must not load the API key")
        self.addCleanup(setattr, api, "load_api_key", orig)
        S.main(["--dry-run", "--out-dir", str(out), "--count", "12"])
        summary = json.loads((out / "summary.json").read_text())
        self.assertEqual((summary["schema_issues"], summary["usd_spent"], summary["planned"]), ([], 0.0, 12))
        self.assertEqual(len(read(out / "dry_run_prompts.jsonl")), 13)
        self.assertFalse((out / "sft.jsonl").exists())

    def test_live_run_requires_prior_spend(self):
        with self.assertRaises(SystemExit):
            S.main(["--out-dir", str(S.OUT_ROOT / f"_unittest_live_{os.getpid()}"), "--count", "1"])


# ---------------------------------------------------------------- opt-in real Docker end-to-end fixture

@unittest.skipUnless(os.environ.get("R4_DOCKER_SMOKE") == "1", "set R4_DOCKER_SMOKE=1 (needs Docker + torch)")
class DockerFixtureEndToEnd(TempDirCase):
    def test_docker_fixture_end_to_end(self):
        """Real swift:6.4 sandbox: author passes 2×, stub fails, wrong fails, cross-checks pass; real screens accept
        the pair and round4_dataset_builder.build(dry_run=True) accepts the JSONL. Fixture is never training data."""
        with S.DockerExecutor(workers=2) as ex:
            att = attempt(executor=ex)
            self.assertEqual(att.checks, {"author": "pass", "stub": "fail", "wrong": "fail", "blind_own": "pass",
                                          "author_on_blind_tests": "pass", "blind_on_author_tests": "pass"})
            self.assertEqual(att.status, "verified")
            self.assertEqual(S.verify(ex, CONTEXT, SOLUTION + "\nlet _ = undefinedSymbol", TESTS), "compile_error")
        sft, rl = S.make_rows("r4syn2_dockerfixture_000", S.slot(0), att.sections, model="deepseek-flash",
                              train_only=True)
        screens = S.BuilderScreens()
        self.assertEqual(screens(sft, rl), [])
        remaining = S.plan(cfg(self.tmp, count=83, start_index=67))
        self.assertEqual([x["index"] for x in remaining], list(range(67, 150)))
        slots = {(x["topic"], x["domain"]) for x in remaining}
        self.assertEqual(len(slots), 83)
        for pilot, expected in zip(S.PRIOR_RUNS, (3, 15, 21), strict=True):
            self.assertTrue(slots.isdisjoint((x["topic"], x["domain"]) for x in read(pilot / "attempts.jsonl")))
            for kind in ("sft", "rl"):
                prior = read(pilot / f"{kind}.jsonl")
                self.assertEqual(len(prior), expected)
                for row in prior:
                    hit, why = screens.corpus.check_record(dict(row, id="new_id", family_id="new_family"))
                    self.assertTrue(hit, why)
                    self.assertIn(pilot.name + ":", why)
        (self.tmp / "sft.jsonl").write_text(json.dumps(sft) + "\n")
        (self.tmp / "rl.jsonl").write_text(json.dumps(rl) + "\n")
        man = builder.build([self.tmp / "sft.jsonl"], [self.tmp / "rl.jsonl"], self.tmp / "build", dry_run=True)
        self.assertTrue(man["dry_run"])
        self.assertEqual((man["totals"]["sft_train"]["rows"], man["totals"]["rl_problems"]["rows"]), (1, 1))
        self.assertTrue(all(man["invariants"].values()), man["invariants"])
        self.assertFalse((self.tmp / "build" / "sft_train.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
