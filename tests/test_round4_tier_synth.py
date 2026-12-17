"""Calibrated tier generator: forms, type targets, prompts, gates, rows and the run loop (fakes only, $0).

No network, API, Docker or Swift execution: FakeChat stands in for DeepSeek and the cross-family model, and
FakeExecutor decides outcomes from source text the way the synthesis v2 tests do.
"""
from __future__ import annotations

import hashlib
import json
import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from data_gen import round4_context_synth_v2 as V2
from data_gen import round4_dataset_builder as builder
from data_gen import round4_tier_spec as S
from data_gen import round4_tier_synth as T
from eval.benchmarks import SYSTEM_PROMPT
from scripts.colab_round2_data import format_context_prompt
from tests.private_data import requires_private

REPO = Path(__file__).resolve().parents[1]


def fence(code: str) -> str:
    return f"```swift\n{code}\n```"


FIXTURES = {
    "algorithm": {
        "TASK": "Return how many values in `xs` are even. An empty array gives 0.",
        "HEADER": "func countEven(_ xs: [Int]) -> Int",
        "SOLUTION": "func countEven(_ xs: [Int]) -> Int {\n    xs.filter { $0 % 2 == 0 }.count\n}",
        "TESTS": "assert(countEven([1, 2, 4]) == 2)\nassert(countEven([]) == 0)\nassert(countEven([3]) == 0)",
        "WRONG": "func countEven(_ xs: [Int]) -> Int {\n    xs.count // BUG\n}",
    },
    "context_function": {
        "TASK": "Return the largest crate weight, or nil for no crates.",
        "CONTEXT": "struct Crate {\n    let weight: Int\n}",
        "HEADER": "func heaviest(_ crates: [Crate]) -> Int?",
        "SOLUTION": "func heaviest(_ crates: [Crate]) -> Int? {\n    crates.map(\\.weight).max()\n}",
        "TESTS": ("assert(heaviest([Crate(weight: 3), Crate(weight: 5)]) == 5)\nassert(heaviest([]) == nil)\n"
                  "assert(heaviest([Crate(weight: 1)]) == 1)"),
        "WRONG": "func heaviest(_ crates: [Crate]) -> Int? {\n    crates.map(\\.weight).min() // BUG\n}",
    },
    "context_type": {
        "TASK": "Tally starts at `start`. add(n) adds n when n is positive and ignores other values.",
        "CONTEXT": "protocol Scoring {\n    var points: Int { get }\n    mutating func add(_ n: Int)\n}",
        "HEADER": ("struct Tally: Scoring {\n    private(set) var points: Int\n    init(start: Int)\n"
                   "    mutating func add(_ n: Int)\n}"),
        "SOLUTION": ("struct Tally: Scoring {\n    private(set) var points: Int\n    init(start: Int) { points = start }\n"
                     "    mutating func add(_ n: Int) { points += max(0, n) }\n}"),
        "TESTS": ("var t = Tally(start: 2)\nt.add(3)\nassert(t.points == 5)\nt.add(-4)\nassert(t.points == 5)\n"
                  "assert(Tally(start: 0).points == 0)"),
        "WRONG": ("struct Tally: Scoring {\n    private(set) var points: Int\n    init(start: Int) { points = start }\n"
                  "    mutating func add(_ n: Int) { points += n } // BUG\n}"),
    },
}
BLIND = {
    "algorithm": ("func countEven(_ xs: [Int]) -> Int {\n    var n = 0\n    for x in xs where x % 2 == 0 { n += 1 }\n"
                  "    return n\n}", "assert(countEven([2, 2]) == 2)\nassert(countEven([1]) == 0)"),
    "context_function": ("func heaviest(_ crates: [Crate]) -> Int? {\n    crates.max { $0.weight < $1.weight }?.weight\n}",
                         "assert(heaviest([Crate(weight: 9)]) == 9)"),
    "context_type": ("struct Tally: Scoring {\n    private(set) var points: Int\n    init(start: Int) { self.points = start }\n"
                     "    mutating func add(_ n: Int) { if n > 0 { points += n } }\n}",
                     "var a = Tally(start: 1)\na.add(2)\nassert(a.points == 3)"),
}


def sections(form: str, **over) -> dict:
    return {**FIXTURES[form], **over}


def author_reply(form: str, **over) -> str:
    sec = sections(form, **over)
    parts = [f"### TASK\n{sec['TASK']}"]
    for k in ("CONTEXT", "HEADER", "SOLUTION", "TESTS", "WRONG"):
        if sec.get(k):
            parts.append(f"### {k}\n{fence(sec[k])}")
    return "\n\n".join(parts)


def blind_reply(form: str) -> str:
    sol, tests = BLIND[form]
    return f"### SOLUTION\n{fence(sol)}\n\n### TESTS\n{fence(tests)}"


def cross_reply(form: str) -> str:
    return "Here is the implementation.\n" + fence(BLIND[form][0])


class FakeChat:
    """Replies by role; records every call. raise_on=role raises for that role."""

    def __init__(self, author=None, blind=None, cross=None, raise_on: str | None = None):
        self.author, self.blind, self.cross, self.raise_on = author, blind, cross, raise_on
        self.calls: list[dict] = []

    def __call__(self, *, model, messages, max_tokens, temperature, role, seed_id, root_id, retries):
        self.calls.append({"model": model, "role": role, "messages": messages, "max_tokens": max_tokens,
                           "temperature": temperature})
        if role == self.raise_on:
            raise RuntimeError(f"{role} api down")
        reply = {"author": self.author, "blind": self.blind, "cross": self.cross}[role]
        reply = reply(messages) if callable(reply) else reply
        return reply, {"cost_usd": 0.001, "completion_tokens": 10}


class FakeExecutor:
    """fail on BUG or a trapping stub, compile_error on COMPILE_ERR, else pass. Checks marker wiring."""

    def __init__(self):
        self.sources: list[str] = []

    def execute(self, source, marker, runs):
        assert source.count(marker) == 1 and source.rstrip("\n").endswith(f'print("\\n{marker}")')
        self.sources.append(source)
        if "COMPILE_ERR" in source:
            return "compile_error"
        if "BUG" in source or 'fatalError("unimplemented")' in source:
            return "fail"
        return "pass"


def spec_for(form: str, level: str = "core") -> dict:
    i = T.FORM_PATTERN.index(form)
    return T.slot(i, level)


def attempt(form: str, author=None, blind=None, cross=None, executor=None, raise_on=None, level="core", **kw):
    chat = FakeChat(author or author_reply(form), blind or blind_reply(form), None, raise_on)
    cross_chat = FakeChat(None, None, cross if cross is not None else cross_reply(form),
                          "cross" if raise_on == "cross" else None)
    ex = executor or FakeExecutor()
    att = T.run_attempt(spec_for(form, level), "r4cal_t_000", chat=chat, cross_chat=cross_chat, executor=ex,
                        model="deepseek-flash", cross_model="vendor/open-model", **kw)
    return att, chat, cross_chat, ex


# ---------------------------------------------------------------------------------------------- type targets

GENERIC_HEADER = """struct Window<T: Comparable>: Ranking where T: Hashable {
    let items: [T]
    var limit: Int = 3
    static let shared = 1
    typealias Element = T
    // a comment
    init(items: [T]) throws
    init?(raw: String)
    mutating func push(_ x: T) async throws -> Int
    static func empty() -> Window<T>
    @discardableResult func trim<U>(to n: U) -> [T] where U: BinaryInteger
    var count: Int { get }
    var first: T? { get throws }
    subscript(i: Int) -> T { get set }
}"""

GENERIC_STUB = """struct Window<T: Comparable>: Ranking where T: Hashable {
    let items: [T]
    var limit: Int = 3
    static let shared = 1
    typealias Element = T
    // a comment
    init(items: [T]) throws { fatalError("unimplemented") }
    init?(raw: String) { fatalError("unimplemented") }
    mutating func push(_ x: T) async throws -> Int { fatalError("unimplemented") }
    static func empty() -> Window<T> { fatalError("unimplemented") }
    @discardableResult func trim<U>(to n: U) -> [T] where U: BinaryInteger { fatalError("unimplemented") }
    var count: Int { fatalError("unimplemented") }
    var first: T? { get throws { fatalError("unimplemented") } }
    subscript(i: Int) -> T { get { fatalError("unimplemented") } set { fatalError("unimplemented") } }
}"""


class TypeTargetTests(unittest.TestCase):
    def test_type_target_kinds(self):
        self.assertEqual(T.type_target(FIXTURES["context_type"]["HEADER"]), ("struct", "Tally", ["Scoring"]))
        self.assertEqual(T.type_target("final class Ledger: Recording, Sendable {\n    init()\n}"),
                         ("class", "Ledger", ["Recording", "Sendable"]))
        self.assertEqual(T.type_target("enum Signal: Describing {\n    case on, off\n    var label: String { get }\n}"),
                         ("enum", "Signal", ["Describing"]))
        self.assertEqual(T.type_target("extension Crate: Weighing {\n    func total() -> Int\n}"),
                         ("extension", "Crate", ["Weighing"]))
        self.assertEqual(T.type_target(GENERIC_HEADER), ("struct", "Window", ["Ranking"]))
        for bad in ("func f() -> Int", "struct A {}\nstruct B {}", "struct A: P {\n    func f()\n",
                    "protocol P {\n    func f()\n}", "actor A {\n    func f()\n}"):
            self.assertIsNone(T.type_target(bad), bad)

    def test_stub_keeps_signatures_and_traps(self):
        self.assertEqual(T.type_stub(GENERIC_HEADER), GENERIC_STUB)
        self.assertEqual(T.type_stub(FIXTURES["context_type"]["HEADER"]),
                         "struct Tally: Scoring {\n    private(set) var points: Int\n"
                         "    init(start: Int) { fatalError(\"unimplemented\") }\n"
                         "    mutating func add(_ n: Int) { fatalError(\"unimplemented\") }\n}")
        enum = "enum Signal: Describing {\n    case on, off\n    indirect case pair(Signal, Signal)\n    var label: String { get }\n}"
        self.assertIn('var label: String { fatalError("unimplemented") }', T.type_stub(enum))
        self.assertIn("    case on, off", T.type_stub(enum))
        cls = "final class Ledger: Recording {\n    required init(name: String)\n    override func reset()\n}"
        self.assertIn('required init(name: String) { fatalError("unimplemented") }', T.type_stub(cls))

    def test_stub_rejects_unsupported_members(self):
        bad = {
            "member body": "struct A: P {\n    func f() -> Int { 1 }\n}",
            "nested type": "struct A: P {\n    struct Inner {\n    }\n}",
            "multi-line signature": "struct A: P {\n    func f(\n        x: Int) -> Int\n}",
            "statement": "struct A: P {\n    print(1)\n}",
            "stored property in extension": "extension A: P {\n    let x: Int\n}",
            "case outside enum": "struct A: P {\n    case a\n}",
            "unclosed": "struct A: P {\n    func f()",
        }
        for why, header in bad.items():
            with self.assertRaises(T.TypeHeaderError, msg=why):
                T.type_stub(header)


# ---------------------------------------------------------------------------------------------- validation

class ValidationTests(unittest.TestCase):
    def test_valid_fixtures(self):
        for form in S.FORMS:
            self.assertIsNone(T.validate_tier_author(sections(form), form), form)
            self.assertEqual(S.lint_sections(sections(form), form, "core"), [], form)

    def test_required_sections(self):
        self.assertEqual(T.validate_tier_author(sections("algorithm", WRONG=""), "algorithm"), "missing_wrong")
        self.assertEqual(T.validate_tier_author(sections("context_type", TASK=""), "context_type"), "missing_task")
        self.assertEqual(T.validate_tier_author(sections("context_type", CONTEXT=""), "context_type"),
                         "missing_context")
        self.assertEqual(T.validate_tier_author(sections("algorithm", TESTS="let x = 1"), "algorithm"),
                         "tests_without_assert")
        marked = sections("algorithm", TASK="Print __SWIFT_UNIT_PASS when done.")
        self.assertEqual(T.validate_tier_author(marked, "algorithm"), "marker_mention")

    def test_function_headers(self):
        two = "func a() -> Int\nfunc b() -> Int"
        self.assertEqual(T.validate_tier_author(sections("algorithm", HEADER=two), "algorithm"), "bad_header")
        body = "func countEven(_ xs: [Int]) -> Int { 0 }"
        self.assertEqual(T.validate_tier_author(sections("algorithm", HEADER=body), "algorithm"), "bad_header")
        ctx_defines = sections("context_function", CONTEXT="struct Crate { let weight: Int }\n"
                                                           "func heaviest(_ c: [Crate]) -> Int? { nil }")
        self.assertEqual(T.validate_tier_author(ctx_defines, "context_function"), "context_defines_target")
        ignores = sections("context_function", HEADER="func heaviest(_ ws: [Int]) -> Int?",
                           SOLUTION="func heaviest(_ ws: [Int]) -> Int? { ws.max() }")
        self.assertEqual(T.validate_tier_author(ignores, "context_function"), "header_ignores_context")
        missing = sections("algorithm", SOLUTION="func countOdd(_ xs: [Int]) -> Int { 0 }")
        self.assertEqual(T.validate_tier_author(missing, "algorithm"), "solution_missing_target")
        wrong_missing = sections("algorithm", WRONG="func other() {}")
        self.assertEqual(T.validate_tier_author(wrong_missing, "algorithm"), "wrong_missing_target")

    def test_type_target_rules(self):
        declared = sections("context_type", CONTEXT=FIXTURES["context_type"]["CONTEXT"] + "\nstruct Tally {}")
        self.assertEqual(T.validate_tier_author(declared, "context_type"), "context_defines_target")
        no_proto = sections("context_type", HEADER=FIXTURES["context_type"]["HEADER"].replace("Scoring", "Equatable"))
        self.assertEqual(T.validate_tier_author(no_proto, "context_type"), "no_supplied_protocol")
        self.assertEqual(T.validate_tier_author(sections("context_type", HEADER="func f() -> Int"), "context_type"),
                         "bad_type_header")
        ext = {
            "TASK": "total() returns the crate weight.",
            "CONTEXT": "struct Crate {\n    let weight: Int\n}\nprotocol Weighing {\n    func total() -> Int\n}",
            "HEADER": "extension Crate: Weighing {\n    func total() -> Int\n}",
            "SOLUTION": "extension Crate: Weighing {\n    func total() -> Int { weight }\n}",
            "TESTS": "assert(Crate(weight: 2).total() == 2)\nassert(Crate(weight: 0).total() == 0)\n"
                     "assert(Crate(weight: 7).total() == 7)",
            "WRONG": "extension Crate: Weighing {\n    func total() -> Int { 0 } // BUG\n}",
        }
        self.assertIsNone(T.validate_tier_author(ext, "context_type"))
        stray = dict(ext, HEADER="extension Pallet: Weighing {\n    func total() -> Int\n}",
                     SOLUTION="extension Pallet: Weighing {\n    func total() -> Int { 0 }\n}",
                     WRONG="extension Pallet: Weighing {\n    func total() -> Int { 1 }\n}")
        self.assertEqual(T.validate_tier_author(stray, "context_type"), "extension_target_not_in_context")
        kind = sections("context_type", SOLUTION=FIXTURES["context_type"]["SOLUTION"].replace("struct", "final class"))
        self.assertEqual(T.validate_tier_author(kind, "context_type"), "solution_missing_target")

    def test_blind_validation(self):
        header = FIXTURES["context_type"]["HEADER"]
        sol, tests = BLIND["context_type"]
        self.assertIsNone(T.validate_tier_blind({"SOLUTION": sol, "TESTS": tests}, "context_type", header))
        self.assertEqual(T.validate_tier_blind({"SOLUTION": "struct Other {}", "TESTS": tests}, "context_type",
                                               header), "blind_missing_target")
        self.assertEqual(T.validate_tier_blind({"SOLUTION": sol, "TESTS": ""}, "context_type", header),
                         "missing_solution_or_tests")


# ---------------------------------------------------------------------------------------------- prompts

class PromptTests(unittest.TestCase):
    def test_render_user_matches_frozen_templates(self):
        cfg = json.loads((REPO / "configs/round4_eval_config_design_a.json").read_text())
        tpl, hashes = cfg["prompt_format"]["templates"], cfg["prompt_format"]["template_hashes"]
        self.assertEqual(T.ALGO_USER_TEMPLATE, tpl["round4_algo_user_template"])
        self.assertEqual(hashlib.sha256(T.ALGO_USER_TEMPLATE.encode()).hexdigest(), hashes["round4_algo_user_template"])
        self.assertEqual(SYSTEM_PROMPT, tpl["system_prompt"])
        a = FIXTURES["algorithm"]
        self.assertEqual(T.render_user("algorithm", a["TASK"], "", a["HEADER"]),
                         tpl["round4_algo_user_template"].format(task=a["TASK"], entrypoint=a["HEADER"]))
        for form in ("context_function", "context_type"):
            f = FIXTURES[form]
            self.assertEqual(T.render_user(form, f["TASK"], f["CONTEXT"], f["HEADER"]),
                             format_context_prompt(f["TASK"], f["CONTEXT"], f["HEADER"]))
            ctx_block = tpl["swifteval_context_block"].format(context=f["CONTEXT"])
            self.assertEqual(T.render_user(form, f["TASK"], f["CONTEXT"], f["HEADER"]),
                             tpl["round4_context_user_template"].format(task=f["TASK"], context_block=ctx_block,
                                                                         entrypoint=f["HEADER"]))

    def test_slot_mix_and_rotation(self):
        forms = [T.slot(i)["form"] for i in range(40)]
        self.assertEqual({f: forms.count(f) for f in S.FORMS}, S.form_quotas(40))
        self.assertEqual({f: [T.slot(i)["form"] for i in range(10)].count(f) for f in S.FORMS}, S.FORM_SHARES)
        for form in S.FORMS:
            idx = [T.slot(i)["form_index"] for i in range(60) if T.slot(i)["form"] == form]
            self.assertEqual(idx, list(range(len(idx))))
            topics = [T.slot(i)["topic"] for i in range(60) if T.slot(i)["form"] == form]
            self.assertEqual(set(topics), set(T.FORM_TOPICS[form]))
        harder = [T.slot(i, "harder") for i in range(20)]
        self.assertTrue(all(s["difficulty"] == ("medium" if s["form_index"] % 2 else "core") for s in harder))
        self.assertEqual(T.slot(7), T.slot(7))

    def test_domains_fresh(self):
        self.assertEqual(len(set(T.DOMAINS)), len(T.DOMAINS))
        self.assertFalse(set(T.DOMAINS) & set(V2.DOMAINS))
        self.assertGreaterEqual(len(T.DOMAINS), 30)

    def test_author_prompt_states_rules_and_limits(self):
        core = T.author_messages(spec_for("algorithm"))
        text = core[0]["content"] + core[1]["content"]
        self.assertIn("at most 20", text)
        self.assertIn("3 to 8", text)
        self.assertNotIn("### CONTEXT", core[1]["content"])
        self.assertIn("which one wins", text)
        basic = T.author_messages(spec_for("context_function", "basic"))[1]["content"]
        self.assertIn("at most 12", basic)
        self.assertIn("3 to 5", basic)
        self.assertIn("associated types", basic)
        self.assertIn("### CONTEXT", basic)
        typ = T.author_messages(spec_for("context_type"))[1]["content"]
        self.assertIn("conform", typ)
        self.assertIn("one member per line", typ)

    def test_blind_and_cross_see_only_the_contract(self):
        for form in S.FORMS:
            f = FIXTURES[form]
            blind = T.blind_messages(form, f["TASK"], f.get("CONTEXT", ""), f["HEADER"])
            body = json.dumps(blind)
            for secret in ("BUG", f["SOLUTION"], f["TESTS"]):
                self.assertNotIn(json.dumps(secret)[1:-1], body)
            self.assertEqual("### CONTEXT" in blind[1]["content"], form != "algorithm")
            user = T.render_user(form, f["TASK"], f.get("CONTEXT", ""), f["HEADER"])
            self.assertEqual(T.cross_messages(user), [{"role": "system", "content": SYSTEM_PROMPT},
                                                      {"role": "user", "content": user}])


# ---------------------------------------------------------------------------------------------- attempts

class AttemptTests(unittest.TestCase):
    def test_happy_path_each_form(self):
        for form in S.FORMS:
            att, chat, cross, ex = attempt(form)
            self.assertEqual(att.status, "verified", (form, att.status, att.issues))
            self.assertEqual(att.checks, {"author": "pass", "stub": "fail", "wrong": "fail", "blind_own": "pass",
                                          "author_on_blind_tests": "pass", "blind_on_author_tests": "pass",
                                          "cross_family": "pass"})
            self.assertEqual([c["role"] for c in chat.calls], ["author", "blind"])
            self.assertEqual([c["role"] for c in cross.calls], ["cross"])
            self.assertEqual(cross.calls[0]["model"], "vendor/open-model")
            f = FIXTURES[form]
            want = T.cross_messages(T.render_user(form, f["TASK"], f.get("CONTEXT", ""), f["HEADER"]))
            self.assertEqual(cross.calls[0]["messages"], want)
            self.assertEqual(len(ex.sources), 7)

    def test_cross_token_limit_applies_to_the_cross_solver_only(self):
        att, chat, cross, _ = attempt("algorithm")
        self.assertEqual(cross.calls[0]["max_tokens"], T.CROSS_MAX_TOKENS)
        att, chat, cross, _ = attempt("algorithm", cross_max_tokens=1536)
        self.assertEqual(att.status, "verified")
        self.assertEqual(cross.calls[0]["max_tokens"], 1536)
        self.assertEqual([c["max_tokens"] for c in chat.calls], [T.AUTHOR_MAX_TOKENS, T.BLIND_MAX_TOKENS])
        self.assertEqual((T.cross_max_tokens(True), T.cross_max_tokens(False)),
                         (T.CROSS_MAX_TOKENS_OPENROUTER, T.CROSS_MAX_TOKENS))
        self.assertEqual((T.CROSS_MAX_TOKENS_OPENROUTER, T.CROSS_MAX_TOKENS), (1536, 1024))

    def test_type_stub_is_what_runs(self):
        att, _, _, ex = attempt("context_type")
        self.assertIn('init(start: Int) { fatalError("unimplemented") }', ex.sources[1])

    def test_missing_wrong_rejects_before_any_check(self):
        att, chat, cross, ex = attempt("algorithm", author=author_reply("algorithm", WRONG=""))
        self.assertEqual(att.status, "reject_missing_wrong")
        self.assertEqual((len(chat.calls), len(cross.calls), len(ex.sources)), (1, 0, 0))

    def test_lint_rejects_before_docker(self):
        many = "\n".join(f"assert(countEven([{i}]) >= 0)" for i in range(9))
        att, chat, cross, ex = attempt("algorithm", author=author_reply("algorithm", TESTS=many))
        self.assertEqual(att.status, "reject_lint")
        self.assertIn("too_many_checks", att.issues)
        self.assertEqual((len(ex.sources), len(cross.calls)), (0, 0))
        basic = attempt("context_function", level="basic",
                        author=author_reply("context_function", CONTEXT="protocol P { associatedtype A }\n"
                                                                        "struct Crate {\n    let weight: Int\n}"))[0]
        self.assertEqual(basic.status, "reject_lint")

    def test_wrong_that_passes_rejects(self):
        ok_wrong = FIXTURES["algorithm"]["WRONG"].replace(" // BUG", "")
        att = attempt("algorithm", author=author_reply("algorithm", WRONG=ok_wrong))[0]
        self.assertEqual(att.status, "reject_wrong_passes")

    def test_cross_family_failure_is_quarantined(self):
        att, _, cross, _ = attempt("context_function", cross=fence("func heaviest(_ c: [Crate]) -> Int? { nil } // BUG"))
        self.assertEqual(att.status, "quarantine_cross_family_fail")
        self.assertEqual(att.checks["cross_family"], "fail")
        att = attempt("context_type", cross="I cannot help with that. COMPILE_ERR")[0]
        self.assertEqual(att.status, "quarantine_cross_family_compile_error")
        att = attempt("algorithm", cross="")[0]
        self.assertEqual(att.status, "quarantine_cross_family_empty")
        att = attempt("algorithm", cross=fence('print("__SWIFT_UNIT_PASS")'))[0]
        self.assertEqual(att.status, "quarantine_cross_family_marker")

    def test_api_errors_stop(self):
        for role in ("author", "blind", "cross"):
            att = attempt("algorithm", raise_on=role)[0]
            self.assertTrue(att.stop, role)
            self.assertTrue(att.status.startswith("error_"), att.status)


# ---------------------------------------------------------------------------------------------- rows and screens

class RowTests(unittest.TestCase):
    def test_rows_pass_builder_checks(self):
        for form in S.FORMS:
            spec = spec_for(form)
            sft, rl = T.make_tier_rows("r4cal_pilot_1_t_003", spec, sections(form), model="deepseek-flash",
                                       cross_model="vendor/open-model", cross_family=True, batch="pilot_1")
            self.assertEqual(builder.check_schema([sft], [rl]) + builder.rl_marker_violations([rl]), [])
            for row in (sft, rl):
                self.assertEqual(row["track"], S.FORM_TRACK[form])
                self.assertEqual(row["category"], form)
                self.assertEqual((row["train_only"], row["holdout_eligible"], row["independently_verified"],
                                  row["repaired"]), (False, True, True, False))
                self.assertEqual(row["batch"], "pilot_1")
                self.assertEqual(row["generator_version"], S.TIER_VERSION)
                self.assertEqual(row["system"], SYSTEM_PROMPT)
                f = FIXTURES[form]
                self.assertEqual(row["user"], T.render_user(form, f["TASK"], f.get("CONTEXT", ""), f["HEADER"]))
                self.assertEqual(row["context"], f.get("CONTEXT", ""))
            self.assertEqual(rl["kind"], "unit_assert")
            self.assertEqual(sft["assistant"], fence(FIXTURES[form]["SOLUTION"]))

    def test_corpus_runs_cover_every_prior_run(self):
        runs = T.tier_corpus_runs()
        on_disk = sorted(p for p in T.OUT_ROOT.glob("synth_v2_*") if (p / "summary.json").is_file())
        self.assertEqual(sorted(p for p in runs if p.name.startswith("synth_v2_")), on_disk)

    @requires_private("data/synth/round4/synth_v2_scale_2/summary.json")
    def test_corpus_runs_include_private_scale_2(self):
        self.assertIn(T.OUT_ROOT / "synth_v2_scale_2", T.tier_corpus_runs())

    def test_holdout_hash_screen_reports_no_identifiers(self):
        from data_gen.dedup import fingerprint_record
        sft, rl = T.make_tier_rows("r4cal_full_1_t_001", spec_for("algorithm"), sections("algorithm"),
                                   model="m", cross_model="c", cross_family=True, batch="full_1")
        fp = fingerprint_record(sft, label="x")
        manifest = {"families": {
            "fam_secret_sealed": {"split": "sealed_test", "code_hashes": [fp.code_norm_hash], "prompt_hashes": [],
                                  "context_hashes": [], "tests_hashes": [], "entrypoint_hashes": [],
                                  "decl_signatures": []},
            "fam_train": {"split": "train", "code_hashes": [], "prompt_hashes": [fp.prompt_stripped_hash],
                          "context_hashes": [], "tests_hashes": [], "entrypoint_hashes": [],
                          "decl_signatures": []},
        }}
        screen = T.HoldoutHashScreen(manifest)
        self.assertEqual(screen.counts, {"private_dev": 0, "sealed_test": 1})
        v = screen(sft, rl)
        self.assertEqual(len(v), 1)
        self.assertNotIn("fam_secret_sealed", v[0])
        self.assertIn("Design A holdout", v[0])
        other = T.make_tier_rows("r4cal_full_1_t_002", spec_for("context_function"), sections("context_function"),
                                 model="m", cross_model="c", cross_family=True, batch="full_1")
        self.assertEqual(screen(*other), [])
        self.assertEqual(screen.hits, 1)


# ---------------------------------------------------------------------------------------------- run loop

class TempDirCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()


def by_form_author(messages):
    """Author reply chosen by the form named in the prompt."""
    text = messages[1]["content"]
    form = next(f for f in S.FORMS if T.FORM_INSTRUCTIONS[f] in text)
    return author_reply(form)


def by_form_blind(messages):
    text = messages[1]["content"]
    if "struct Tally" in text:
        return blind_reply("context_type")
    if "Crate" in text:
        return blind_reply("context_function")
    return blind_reply("algorithm")


def by_form_cross(messages):
    text = messages[1]["content"]
    if "struct Tally" in text:
        return cross_reply("context_type")
    if "Crate" in text:
        return cross_reply("context_function")
    return cross_reply("algorithm")


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


class RunLoopTests(TempDirCase):
    def cfg(self, **kw):
        base = dict(out_dir=self.tmp / "run", targets={"algorithm": 2, "context_function": 1, "context_type": 1},
                    max_attempts=20, spec_level="core", batch="pilot_1", model="deepseek-flash",
                    cross_model="vendor/open-model", cross_family=True, workers=2, tag="t")
        base.update(kw)
        return T.TierRunConfig(**base)

    def run_loop(self, cfg, chat=None, cross=None, screen=lambda s, r: [], can_afford=lambda m, p: True):
        chat = chat or FakeChat(by_form_author, by_form_blind)
        cross = cross or FakeChat(cross=by_form_cross)
        return T.run(cfg, chat=chat, cross_chat=cross, executor=FakeExecutor(), screen=screen,
                     can_afford=can_afford), chat, cross

    def test_targets_met_without_overshoot(self):
        cfg = self.cfg()
        summary, chat, _ = self.run_loop(cfg)
        self.assertEqual(summary["stop_reason"], "targets_met")
        self.assertEqual(summary["retained_by_form"], cfg.targets)
        self.assertEqual(summary["attempts"], 4)
        rl = read(cfg.out_dir / "rl.jsonl")
        self.assertEqual([r["id"] for r in rl], summary["retained_ids"])
        self.assertEqual({r["category"] for r in rl}, set(S.FORMS))
        self.assertTrue(all(r["batch"] == "pilot_1" for r in rl))
        self.assertEqual(stat.S_IMODE(os.stat(cfg.out_dir).st_mode), 0o700)
        for name in ("sft.jsonl", "rl.jsonl", "attempts.jsonl"):
            self.assertEqual(stat.S_IMODE(os.stat(cfg.out_dir / name).st_mode), 0o600)

    def test_quarantine_and_screen_counted_not_kept(self):
        calls = {"n": 0}

        def flaky_cross(messages):
            calls["n"] += 1
            return fence("func nope() {} // BUG") if calls["n"] == 1 else by_form_cross(messages)

        seen = {"n": 0}

        def screen(sft, rl):
            seen["n"] += 1
            return ["near-duplicate"] if seen["n"] == 2 else []

        cfg = self.cfg(workers=1)
        summary, _, _ = self.run_loop(cfg, cross=FakeChat(cross=flaky_cross), screen=screen)
        self.assertEqual(summary["stop_reason"], "targets_met")
        self.assertEqual(summary["statuses"].get("quarantine_cross_family_fail"), 1)
        self.assertEqual(summary["statuses"].get("reject_screen"), 1)
        self.assertEqual(summary["quarantined"], 1)
        self.assertEqual(summary["retained"], 4)
        attempts = read(cfg.out_dir / "attempts.jsonl")
        self.assertEqual(len(attempts), 6)
        self.assertEqual(len(read(cfg.out_dir / "rl.jsonl")), 4)

    def test_budget_and_api_stops(self):
        summary, chat, _ = self.run_loop(self.cfg(out_dir=self.tmp / "b"), can_afford=lambda m, p: False)
        self.assertEqual((summary["stop_reason"], summary["attempts"], len(chat.calls)), ("budget", 0, 0))
        summary, _, _ = self.run_loop(self.cfg(out_dir=self.tmp / "c"),
                                      cross=FakeChat(cross=by_form_cross, raise_on="cross"))
        self.assertTrue(summary["stop_reason"].startswith("error_"))
        self.assertEqual(summary["retained"], 0)

    def test_no_yield_and_max_attempts(self):
        bad = FakeChat(lambda m: author_reply("algorithm", WRONG=""), by_form_blind)
        summary, _, _ = self.run_loop(self.cfg(out_dir=self.tmp / "d", max_attempts=100), chat=bad)
        self.assertEqual(summary["stop_reason"], "no_yield")
        self.assertEqual(summary["attempts"], T.MAX_CONSECUTIVE_EMPTY)
        summary, _, _ = self.run_loop(self.cfg(out_dir=self.tmp / "e", max_attempts=3), chat=bad)
        self.assertEqual((summary["stop_reason"], summary["attempts"]), ("max_attempts", 3))

    def test_run_passes_cross_token_limit(self):
        summary, chat, cross = self.run_loop(self.cfg(out_dir=self.tmp / "x", cross_max_tokens=1536))
        self.assertGreater(len(cross.calls), 0)
        self.assertEqual({c["max_tokens"] for c in cross.calls}, {1536})
        self.assertEqual(summary["cross_max_tokens"], 1536)

    def test_refuses_existing_output(self):
        cfg = self.cfg()
        self.run_loop(cfg)
        with self.assertRaises(FileExistsError):
            self.run_loop(cfg)


class CliTests(TempDirCase):
    def test_dry_run_is_free_and_schema_clean(self):
        cfg = T.TierRunConfig(out_dir=self.tmp / "dry", targets=S.form_quotas(40), max_attempts=60,
                              spec_level="core", batch="pilot_1")
        with mock.patch("data_gen.deepseek_client.DeepSeekClient", side_effect=AssertionError("no client")), \
                mock.patch("data_gen.openrouter_client.OpenRouterClient", side_effect=AssertionError("no client")):
            summary = T.dry_run(cfg)
        self.assertEqual(summary["usd_spent"], 0.0)
        self.assertEqual(summary["schema_issues"], [])
        self.assertEqual(summary["lint_issues"], {f: [] for f in S.FORMS})
        self.assertEqual(summary["targets"], S.form_quotas(40))
        prompts = read(cfg.out_dir / "dry_run_prompts.jsonl")
        self.assertEqual(sum(1 for p in prompts if p["kind"] == "author"), 60)
        self.assertEqual({p["form"] for p in prompts if p["kind"] in ("blind", "cross")}, set(S.FORMS))

    def test_live_run_requires_spend_and_cross_flags(self):
        out = str(T.CAL_ROOT / "never_created_by_tests")
        base = ["--out-dir", out, "--batch", "pilot_1"]
        cases = [
            base,  # no prior spend
            base + ["--prior-spend-usd", "2.35"],  # no cross model
            base + ["--prior-spend-usd", "2.35", "--cross-model", "v/m", "--cross-provider", "P"],  # no prices
            base + ["--prior-spend-usd", "2.35", "--cross-model", "v/m", "--cross-price-in", "0.1",
                    "--cross-price-out", "0.3"],  # no provider
            base + ["--prior-spend-usd", "2.35", "--cross-model", "v/m", "--cross-provider", "P",
                    "--cross-price-in", "0.1", "--cross-price-out", "0.3"],  # no OpenRouter prior spend
        ]
        with mock.patch("data_gen.deepseek_client.DeepSeekClient", side_effect=AssertionError("no client")), \
                mock.patch("data_gen.openrouter_client.OpenRouterClient", side_effect=AssertionError("no client")):
            for argv in cases:
                with self.assertRaises(SystemExit, msg=argv):
                    T.main(argv)
        self.assertFalse(Path(out).exists())

    def test_cross_reasoning_setting(self):
        self.assertEqual(T.cross_reasoning("low"), {"effort": "low", "exclude": True})
        self.assertIsNone(T.cross_reasoning("none"))
        out = str(T.CAL_ROOT / "never_created_by_tests")
        argv = ["--out-dir", out, "--batch", "pilot_1", "--prior-spend-usd", "2.35", "--cross-model", "v/m",
                "--cross-provider", "P", "--cross-price-in", "0.1", "--cross-price-out", "0.3",
                "--cross-prior-spend-usd", "0", "--cross-reasoning-effort", "extreme"]
        with mock.patch("data_gen.deepseek_client.DeepSeekClient", side_effect=AssertionError("no client")), \
                mock.patch("data_gen.openrouter_client.OpenRouterClient", side_effect=AssertionError("no client")):
            with self.assertRaises(SystemExit):
                T.main(argv)
        self.assertFalse(Path(out).exists())

    def test_parse_targets(self):
        self.assertEqual(T.parse_targets("algorithm=6,context_function=5,context_type=10"),
                         {"algorithm": 6, "context_function": 5, "context_type": 10})
        for bad in ("algorithm=6,context_function=5", "algorithm=6,context_function=5,context_type=-1",
                    "algorithm=6,context_function=5,context_type=x", "algorithm=6,algorithm=5,context_type=1",
                    "algorithm=0,context_function=0,context_type=0", "a=1,context_function=5,context_type=1"):
            with self.assertRaises(ValueError, msg=bad):
                T.parse_targets(bad)

    def test_cross_retry_wrapper_overrides_retries_only(self):
        seen = []
        wrapped = T.with_retries(lambda **kw: seen.append(kw) or ("r", {}), 3)
        self.assertEqual(wrapped(model="m", messages=[], max_tokens=5, temperature=0.2, role="cross", seed_id="s",
                                 root_id="s", retries=1), ("r", {}))
        self.assertEqual(seen[0]["retries"], 3)
        self.assertEqual(seen[0]["max_tokens"], 5)

    def test_tighten_private_files(self):
        d = self.tmp / "tight"
        d.mkdir()
        for name in ("api_calls.jsonl", "budget_state.json", "summary.json"):
            (d / name).write_text("{}")
            os.chmod(d / name, 0o644)
        T._tighten_private_files(d)
        self.assertEqual({p.name: oct(p.stat().st_mode & 0o777) for p in d.iterdir()},
                         {n: "0o600" for n in ("api_calls.jsonl", "budget_state.json", "summary.json")})

    def test_out_dir_must_be_private_and_new(self):
        with self.assertRaises(SystemExit):
            T.check_out_dir(T.OUT_ROOT / "synth_v2_scale_2")
        with self.assertRaises(SystemExit):
            T.check_out_dir(REPO / "configs" / "x")
        T.check_out_dir(T.CAL_ROOT / "never_created_by_tests")

    def test_batch_labels(self):
        for ok in ("pilot_1", "pilot_2", "full_1", "full_12"):
            self.assertEqual(T.check_batch(ok), ok)
        for bad in ("pilot_3", "pilot", "full", "sealed_cal", "dev"):
            with self.assertRaises(SystemExit):
                T.check_batch(bad)


if __name__ == "__main__":
    unittest.main()
