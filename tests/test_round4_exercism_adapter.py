"""Offline tests for the Round 4 `exercism/swift` train_only adapter (no network, no Docker unless opted in)."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from data_gen import round4_exercism_adapter as A
from eval.benchmarks import marker_passed, new_pass_marker, redact_markers
from scripts.colab_phase1_data import assemble_unit_test_swift

MIT = "MIT License\n\nCopyright (c) fixture\n"
COMMIT = "a" * 40

SUITE = '''import Foundation
import Testing

@testable import Widget

let RUNALL = Bool(ProcessInfo.processInfo.environment["RUNALL", default: "false"]) ?? false

@Suite struct WidgetTests {
  @Test("first")
  func testFirst() {
    #expect(double(2) == 4)
  }

  @Test("second", .enabled(if: RUNALL))
  func testSecond() throws {
    #expect(throws: WidgetError.negative) {
      try checked(-1)
    }
    #expect(throws: Never.self) { try checked(1) }
  }

  @Test(
    "a very long name split by swift-format",
    .enabled(if: RUNALL))
  func
    testThird()
    throws
  {
    #expect("#expect(not a macro)" != "")
    #expect(throws: (any Error).self) { try checked(-2) }
  }
}
'''

REFERENCE = '''import Foundation

enum WidgetError: Error {
    case negative
}

func double(_ x: Int) -> Int {
    return x * 2
}

func checked(_ x: Int) throws -> Int {
    if x < 0 { throw WidgetError.negative }
    return x
}
'''


def make_snapshot(root: Path, *, commit: str = COMMIT, license_text: str = MIT, packed: bool = False) -> None:
    (root / ".git/refs/heads").mkdir(parents=True)
    (root / ".git/HEAD").write_text("ref: refs/heads/main\n")
    if packed:
        (root / ".git/packed-refs").write_text(f"# pack-refs\n{commit} refs/heads/main\n")
    else:
        (root / ".git/refs/heads/main").write_text(commit + "\n")
    (root / "LICENSE").write_text(license_text)
    ex = root / "exercises/practice/widget"
    (ex / "Sources/Widget").mkdir(parents=True)
    (ex / "Tests/WidgetTests").mkdir(parents=True)
    (ex / ".meta/Sources/Widget").mkdir(parents=True)
    (ex / ".docs").mkdir(parents=True)
    (ex / "Sources/Widget/Widget.swift").write_text("// Write your code here.\n")
    (ex / "Tests/WidgetTests/WidgetTests.swift").write_text(SUITE)
    (ex / ".meta/Sources/Widget/WidgetExample.swift").write_text(REFERENCE)
    (ex / ".docs/instructions.md").write_text("# Widget\n\nDouble numbers and reject negatives.\n")
    (ex / ".meta/config.json").write_text(json.dumps({"files": {
        "solution": ["Sources/Widget/Widget.swift"], "test": ["Tests/WidgetTests/WidgetTests.swift"],
        "example": [".meta/Sources/Widget/WidgetExample.swift"]}}))
    ex2 = root / "exercises/practice/gadget"
    for sub in ("Sources/Gadget", "Tests/GadgetTests", ".meta/Sources/Gadget", ".docs"):
        (ex2 / sub).mkdir(parents=True)
    (ex2 / "Sources/Gadget/Gadget.swift").write_text("func triple(_ x: Int) -> Int {\n}\n")
    (ex2 / "Tests/GadgetTests/GadgetTests.swift").write_text(
        "import Testing\n@testable import Gadget\n@Suite struct GadgetTests {\n  @Test func testTriple() {\n"
        "    #expect(triple(3) == 9)\n  }\n}\n")
    (ex2 / ".meta/Sources/Gadget/GadgetExample.swift").write_text("func triple(_ x: Int) -> Int {\n    x * 3\n}\n")
    (ex2 / ".docs/instructions.md").write_text("Triple a number.\n")
    (ex2 / ".meta/config.json").write_text(json.dumps({"files": {
        "solution": ["Sources/Gadget/Gadget.swift"], "test": ["Tests/GadgetTests/GadgetTests.swift"],
        "example": [".meta/Sources/Gadget/GadgetExample.swift"]}}))
    (root / "config.json").write_text(json.dumps({"exercises": {"concept": [], "practice": [
        {"slug": "widget", "topics": ["exception_handling"], "difficulty": 2},
        {"slug": "gadget", "topics": ["math"], "difficulty": 1}]}}))


def lic_sha(text: str = MIT) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class TempDirCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)


class SnapshotPinTests(TempDirCase):
    def test_pinned_snapshot_passes(self):
        make_snapshot(self.tmp)
        pin = A.verify_snapshot(self.tmp, COMMIT, lic_sha())
        self.assertEqual(pin["commit"], COMMIT)

    def test_packed_refs_resolution(self):
        make_snapshot(self.tmp, packed=True)
        self.assertEqual(A.read_head_sha(self.tmp), COMMIT)

    def test_commit_mismatch_fails_closed(self):
        make_snapshot(self.tmp, commit="b" * 40)
        with self.assertRaises(SystemExit) as cm:
            A.verify_snapshot(self.tmp, COMMIT, lic_sha())
        self.assertIn("commit mismatch", str(cm.exception))

    def test_license_mismatch_fails_closed(self):
        make_snapshot(self.tmp, license_text=MIT + "tampered\n")
        with self.assertRaises(SystemExit) as cm:
            A.verify_snapshot(self.tmp, COMMIT, lic_sha())
        self.assertIn("LICENSE", str(cm.exception))

    def test_missing_git_fails_closed(self):
        make_snapshot(self.tmp)
        shutil.rmtree(self.tmp / ".git")
        with self.assertRaises(SystemExit):
            A.verify_snapshot(self.tmp, COMMIT, lic_sha())

    def test_non_mit_license_fails_closed(self):
        text = "Apache License\n"
        make_snapshot(self.tmp, license_text=text)
        with self.assertRaises(SystemExit):
            A.verify_snapshot(self.tmp, COMMIT, lic_sha(text))


class LexerTests(unittest.TestCase):
    def test_mask_blanks_strings_comments_and_interpolation(self):
        src = 'let a = "x { \\(f("}")) " // c {\n/* a /* b */ { */ let r = #"q " {"#\nlet m = """\n {\n """\n'
        m = A.mask_swift(src)
        self.assertEqual(len(m), len(src))
        self.assertEqual(m.count("{"), 0)
        self.assertEqual(m.count("\n"), src.count("\n"))

    def test_strip_comments_keeps_strings(self):
        self.assertEqual(A.strip_comments('let s = "// not a comment" // yes').rstrip(),
                         'let s = "// not a comment"')

    def test_split_items_swift_format_layout(self):
        src = "@Test(\n  \"n\",\n  .enabled(if: RUNALL))\nfunc\n  testX()\n  throws\n{\n  f()\n}\nlet y = 1\n"
        ds = A.decls(src)
        self.assertEqual([(d.kind, d.name) for d in ds], [("func", "testX"), ("let", "y")])
        self.assertEqual(ds[0].attrs[0][0], "Test")


class TranslatorTests(unittest.TestCase):
    def tr(self, text: str) -> A.Translation:
        return A.translate_tests([("Tests/T.swift", text)])

    def test_runall_tests_all_run_and_imports_stripped(self):
        t = self.tr(SUITE)
        self.assertTrue(t.ok, t.diagnostics)
        self.assertEqual([x.func for x in t.tests], ["testFirst", "testSecond", "testThird"])
        h = A.mask_swift(t.harness)
        self.assertNotIn(".enabled", h)
        self.assertNotIn("@Test", h)
        self.assertNotIn("@Suite", h)
        self.assertNotIn("import Testing", t.harness.replace("// [r4 dropped] import Testing", ""))
        self.assertNotIn("@testable import Widget", t.harness.replace("// [r4 dropped] @testable import Widget", ""))
        for f in ("testFirst", "testSecond", "testThird"):
            self.assertIn(f"try __s.{f}()", t.harness)
        self.assertIn("__r4Finish(expectedTests: 3)", t.harness)

    def test_expect_throws_and_expect_rewritten_in_code_only(self):
        t = self.tr(SUITE)
        self.assertIn("__r4ExpectThrows(WidgetError.negative)", t.harness)
        self.assertIn("__r4ExpectThrows(Never.self)", t.harness)
        self.assertIn("__r4ExpectThrows((any Error).self)", t.harness)
        self.assertIn('__r4Expect("#expect(not a macro)" != "")', t.harness)  # string literal untouched
        self.assertNotRegex(A.mask_swift(t.harness), r"#expect|#require")
        self.assertEqual(t.n_expectations, 5)

    def fails_with(self, text: str, needle: str) -> None:
        t = self.tr(text)
        self.assertFalse(t.ok)
        self.assertEqual(t.harness, "")
        self.assertTrue(any(needle in d for d in t.diagnostics), t.diagnostics)

    def test_other_traits_fail_closed(self):
        self.fails_with('import Testing\n@Suite struct S {\n @Test("x", .disabled("flaky")) func t() { #expect(true) }\n}\n',
                        "unsupported_trait")
        self.fails_with('import Testing\n@Suite struct S {\n @Test(.enabled(if: OTHER)) func t() { #expect(true) }\n}\n',
                        "unsupported_trait")
        self.fails_with('import Testing\n@Suite(.serialized) struct S {\n @Test func t() { #expect(true) }\n}\n',
                        "unsupported_trait")

    def test_parameterized_async_and_macros_fail_closed(self):
        self.fails_with('import Testing\n@Suite struct S {\n @Test(arguments: [1, 2]) func t(x: Int) { #expect(x > 0) }\n}\n',
                        "unsupported")
        self.fails_with('import Testing\n@Suite struct S {\n @Test func t() async { #expect(true) }\n}\n',
                        "unsupported_async_test")
        self.fails_with('import Testing\n@Suite struct S {\n @Test func t() { withKnownIssue { #expect(false) } }\n}\n',
                        "withKnownIssue")
        self.fails_with('import Testing\n@Suite struct S {\n @Test func t() { #warning("x"); #expect(true) }\n}\n',
                        "unsupported_macro")
        self.fails_with('import Testing\n#if os(Linux)\n@Suite struct S {\n @Test func t() { #expect(true) }\n}\n#endif\n',
                        "unsupported_conditional_compilation")

    def test_other_imports_and_nested_suites_fail_closed(self):
        self.fails_with('import Testing\nimport RealModule\n@Suite struct S {\n @Test func t() { #expect(true) }\n}\n',
                        "unsupported_import")
        self.fails_with('import Testing\n@Suite struct S {\n @Suite struct Inner {\n  @Test func t() { #expect(true) }\n }\n'
                        ' @Test func u() { #expect(true) }\n}\n', "unsupported_nested_suite")
        self.fails_with('import XCTest\nclass T: XCTestCase {\n func testX() { XCTAssertTrue(true) }\n}\n',
                        "XCTest")

    def test_no_tests_fails_closed(self):
        self.fails_with("import Testing\nstruct S {}\n", "no_tests_found")

    def test_empty_upstream_test_is_a_warning(self):
        t = self.tr('import Testing\n@Suite struct S {\n @Test func a() { #expect(true) }\n @Test func b() {}\n}\n')
        self.assertTrue(t.ok)
        self.assertEqual(t.warnings, ["upstream_test_without_expectation:S.b"])

    def test_issue_record_and_require(self):
        t = self.tr('import Testing\n@Suite struct S {\n @Test func a() throws {\n  let v = try #require(Int("3"))\n'
                    '  if v != 3 { Issue.record("bad") }\n }\n}\n')
        self.assertTrue(t.ok, t.diagnostics)
        self.assertIn('try __r4Require(Int("3"))', t.harness)
        self.assertIn('__r4IssueRecord("bad")', t.harness)

    def test_marker_exact_line_and_redaction(self):
        t = self.tr(SUITE)
        marker = new_pass_marker("__SWIFT_UNIT_PASS")
        self.assertNotIn(marker, t.harness)
        self.assertNotIn("__SWIFT_UNIT_PASS", t.harness)
        prog = assemble_unit_test_swift(REFERENCE, t.harness, marker=marker)
        self.assertTrue(prog.rstrip().endswith(f'print("\\n{marker}")'))
        self.assertTrue(prog.index("__r4Finish(") < prog.index(marker))
        self.assertTrue(marker_passed(f"R4EXM_SUMMARY x\n\n{marker}\n", marker))
        self.assertFalse(marker_passed(f"noise{marker}\n", marker))
        self.assertNotIn(marker, redact_markers(f"diag {marker}", marker))

    def test_summary_counts(self):
        out = "x\nR4EXM_SUMMARY tests_run=3 tests_expected=3 expectations=5 failures=0\n"
        self.assertEqual(A.summary_counts(out), {"tests_run": 3, "tests_expected": 3, "expectations": 5,
                                                 "failures": 0})
        self.assertIsNone(A.summary_counts(out + out))  # a duplicated summary is never trusted
        self.assertIsNone(A.summary_counts("nothing"))


class SplitAndRecordTests(TempDirCase):
    def setUp(self) -> None:
        super().setUp()
        make_snapshot(self.tmp)
        self.exs = {e.slug: e for e in A.load_exercises(self.tmp)}

    def test_error_enum_becomes_context_and_solution_is_verbatim_rest(self):
        ex = self.exs["widget"]
        sp = A.split_context(ex)
        self.assertEqual(sp.context_origin, "reference")
        self.assertIn("enum WidgetError: Error", sp.context)
        self.assertNotIn("enum WidgetError", sp.solution)
        self.assertIn("func double(_ x: Int) -> Int {\n    return x * 2\n}", sp.solution)
        self.assertEqual(sp.entrypoint, "func double(_ x: Int) -> Int\n\nfunc checked(_ x: Int) throws -> Int")
        self.assertEqual(A.classify(ex)["class"], "splittable_context")
        self.assertEqual(A.classify(self.exs["gadget"])["class"], "algo_unit")

    def test_editor_file_is_native_context(self):
        ex = self.exs["widget"]
        ex.editor_files = [("Sources/Widget/Err.swift", "import Foundation\nenum WidgetError: Error {\n    case negative\n}\n")]
        sp = A.split_context(ex)
        self.assertEqual(sp.context_origin, "editor")
        self.assertEqual(sp.context.count("enum WidgetError"), 1)  # the reference copy is not repeated
        self.assertNotIn("enum WidgetError", sp.solution)

    def test_fatal_body_stub(self):
        stub = A.fatal_body_stub(A.split_context(self.exs["widget"]).solution)
        self.assertEqual(stub.count('fatalError("r4-negative-control")'), 2)
        self.assertNotIn("x * 2", stub)

    def test_records_are_train_only_and_never_holdout(self):
        ex = self.exs["widget"]
        sp, tr = A.split_context(ex), A.translate_tests(ex.test_files)
        sft, rl = A.build_records(ex, sp, tr, "fam_exm_x", "context_unit")
        for r in (sft, rl):
            self.assertIs(r["train_only"], True)
            self.assertIs(r["holdout_eligible"], False)
            self.assertEqual(r["source"], "exercism_swift")
            self.assertEqual(r["source_commit"], A.PINNED_COMMIT)
            self.assertEqual(r["license"], "MIT")
        self.assertTrue(sft["assistant"].startswith("```swift\n"))
        self.assertIn("These declarations already exist", sft["user"])
        bad = dict(sft, holdout_eligible=True)
        with self.assertRaises(SystemExit):
            A.assert_tags(bad)

    def test_selection_is_deterministic_context_only_one_per_family(self):
        cat = [
            {"slug": "a", "class": "native_context", "target_topics": ["errors_optionals"]},
            {"slug": "b", "class": "splittable_context", "target_topics": ["errors_optionals", "collections"]},
            {"slug": "c", "class": "algo_unit", "target_topics": ["errors_optionals", "collections", "x"]},
            {"slug": "d", "class": "splittable_context", "target_topics": ["errors_optionals", "collections"]},
            {"slug": "e", "class": "unsuitable", "target_topics": []},
        ]
        fams = {s: {"family_id": f"f_{s}"} for s in "abcde"}
        fams["d"] = {"family_id": "f_b"}  # b and d share a family
        sel = A.select_sample(cat, fams, k=20)
        self.assertEqual(sel, A.select_sample(list(reversed(cat)), fams, k=20))
        self.assertEqual({s["slug"] for s in sel} & {"c", "e"}, set())
        self.assertEqual(len({s["family_id"] for s in sel}), len(sel))
        self.assertEqual(sel[-1]["slug"], "a")  # fewer target topics ranks later
        self.assertEqual(len(A.select_sample(cat, fams, k=1)), 1)

    def test_catalog_replay_is_byte_identical(self):
        out1, out2 = self.tmp / "o1", self.tmp / "o2"
        A.cmd_catalog(out1, self.tmp, verify=False)
        A.cmd_catalog(out2, self.tmp, verify=False)
        for name in ("catalog.json", "sample_sft_train_only.jsonl", "sample_rl_train_only.jsonl"):
            self.assertEqual((out1 / name).read_bytes(), (out2 / name).read_bytes(), name)
        rows = [json.loads(x) for x in (out1 / "sample_sft_train_only.jsonl").read_text().splitlines()]
        self.assertEqual([r["id"] for r in rows], ["r4_exm_widget"])
        self.assertTrue(all(r["train_only"] is True and r["holdout_eligible"] is False for r in rows))
        man = A.write_manifest(out1)
        self.assertEqual(set(man), {"catalog.json", "sample_sft_train_only.jsonl", "sample_rl_train_only.jsonl"})


@unittest.skipUnless(A.SNAPSHOT.is_dir(), "pinned exercism/swift snapshot not present")
class PinnedSnapshotTests(unittest.TestCase):
    def test_pinned_snapshot_and_inventory(self):
        A.verify_snapshot()
        exs = A.load_exercises()
        self.assertEqual(len(exs), 124)
        self.assertEqual(sum(e.kind == "concept" for e in exs), 18)


@unittest.skipUnless(os.environ.get("R4_DOCKER_TESTS") == "1", "set R4_DOCKER_TESTS=1 to run the Docker check")
class DockerTests(TempDirCase):
    def test_fixture_positive_and_negative_controls(self):
        make_snapshot(self.tmp)
        exs = {e.slug: e for e in A.load_exercises(self.tmp)}
        res = A.docker_sample(exs, [{"slug": "widget"}], workers=2)[0]
        self.assertTrue(res["positive_pass_2x"], res)
        self.assertTrue(res["parity_tests_run_equals_parsed"], res)
        self.assertTrue(res["negative_starter_stub_failed"])
        self.assertTrue(res["negative_fatal_bodies_failed"])


if __name__ == "__main__":
    unittest.main()
