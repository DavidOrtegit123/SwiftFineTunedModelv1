"""Round 4 §2 supplied-context Swift synthesis runner v2 (DeepSeek author + blind verifier, Docker-verified).

The real Swift 6.4 compiler in the disposable Docker sandbox is the only Swift validator: replies are split into
fenced sections and nothing else is parsed. Per attempt:

1. **Author call** → `TASK` (prose), `CONTEXT`, `HEADER`, `SOLUTION`, `TESTS`, optional `WRONG` (fenced Swift).
2. **Author checks** (Docker): CONTEXT+SOLUTION+TESTS passes 2× with a fresh per-job secret marker; the
   `fatalError` stub built from HEADER compiles and fails; WRONG (when given) does not pass.
3. **Blind call** sees only TASK + CONTEXT + HEADER and returns its own `SOLUTION` + `TESTS`.
4. **Cross-check** (Docker): blind solution passes its own tests 2×, author solution passes blind tests, blind
   solution passes author tests.
5. **Screens**: builder schema + RL marker check, `HeldOutDedup`, detector v2 (`restriction == none`), trainer SFT
   prefix/length (`max_seq_len` 2048) and a near-duplicate check against the existing Round 4/v3 training corpora.

Retained rows (`sft.jsonl`, `rl.jsonl`) are directly consumable by `round4_dataset_builder.py`. New synthesis is
training-only by default (Design A). Stops at `--count` attempts, at the spend cap, or after 10 consecutive attempts
with nothing retained.

    uv run --offline --no-sync --with torch --with transformers python -m data_gen.round4_context_synth_v2 \\
        --out-dir data/synth/round4/synth_v2_scale_2 --start-index 67 --count 83 --max-usd 0.40 --prior-spend-usd 2.264146724
    uv run --offline python -m data_gen.round4_context_synth_v2 --dry-run --out-dir data/synth/round4/synth_v2_dry
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol

from data_gen import round4_dataset_builder as builder
from eval.benchmarks import ANY_FENCE_RE, SWIFT_FENCE_RE, SYSTEM_PROMPT, code_mentions_marker, new_pass_marker
from scripts.colab_phase1_data import assemble_unit_test_swift
from scripts.colab_round2_data import format_context_prompt

ROOT = builder.ROOT
OUT_ROOT = ROOT / "data/synth/round4"
VERSION = "r4-context-synth-v2.3"
SOURCE = "deepseek_context_synth_v2"
MODELS = ("deepseek-flash", "deepseek-v4-pro")
TOPICS = ("generics", "protocols", "codable_foundation", "errors", "value_semantics", "collections")
TOPIC_HINTS = {
    "generics": "generic functions or types with constraints, `where` clauses or `associatedtype`",
    "protocols": "protocols with requirements, extensions with default implementations and conforming types",
    "codable_foundation": "`Codable` models encoded/decoded with JSONEncoder/JSONDecoder or other Foundation APIs",
    "errors": "a typed `Error` enum, `throws` functions and well-defined error precedence",
    "value_semantics": "structs with `mutating` methods, copies that must not alias, and `inout` parameters",
    "collections": "Dictionary/Set/Array transformations, grouping, ordering and stable tie-breaking",
}
DOMAINS = ("kayak races", "seed exchanges", "potluck dishes", "wind turbines", "bus transfers",
           "concert setlists", "tide tables", "board game tiles", "parcel lockers", "paint swatches",
           "robot waypoints", "bird nests", "film festivals", "music lessons", "campsite bookings",
           "language courses", "vegetable boxes", "rowing crews", "coral surveys", "bakery batches",
           "ski lifts", "bicycle repairs", "archery scores", "piano keys", "marathon checkpoints")
PRIOR_RUNS = (OUT_ROOT / "synth_v2_pilot_1", OUT_ROOT / "synth_v2_pilot_2", OUT_ROOT / "synth_v2_scale_1")
SECTIONS = ("TASK", "CONTEXT", "HEADER", "SOLUTION", "TESTS", "WRONG")
CODE_SECTIONS = ("CONTEXT", "HEADER", "SOLUTION", "TESTS", "WRONG")
SECTION_RE = re.compile(r"(?m)^[ \t]*#{1,4}[ \t]*(" + "|".join(SECTIONS) + r")[ \t]*:?[ \t]*$")
FUNC_NAME_RE = re.compile(r"\bfunc\s+([A-Za-z_]\w*)")
MAX_CONSECUTIVE_EMPTY = 10
AUTHOR_MAX_TOKENS = 3200
BLIND_MAX_TOKENS = 2400

RULES = """Target: Swift 6.4 on Linux, compiled with `swiftc -swift-version 5 -Onone` as one main.swift file.
Foundation is available. Never use UIKit, SwiftUI, AppKit, Combine, XCTest, networking, files, clocks, randomness,
sleeps, environment variables, processes or detached/unstructured tasks. Everything must be deterministic.
Use normal, idiomatic Swift: comments, string literals, generics, protocols, `throws`, `mutating`, closures and
Foundation are all welcome.
TESTS are top-level statements using `assert(...)` only (no print, no exit, no test framework). Wrap throwing calls
in `do { ... } catch { ... }` or use `try?`/`try!` deliberately; use top-level `await` for async functions.
Write four focused cases with small inputs covering normal behavior, boundaries and applicable error paths.
Bind throwing or async results to locals before asserting. Explicitly type empty generic inputs.
Check each expected value against the contract before writing the assertion, including arithmetic and ordering.
Reply with Markdown sections, each a line `### NAME` followed by its content. Code goes in one ```swift fence."""

AUTHOR_TEMPLATE = """Design ONE fresh, self-contained Swift programming task about {domain} that exercises {hint}.
It must be original (not a well-known textbook, LeetCode, HumanEval or Exercism problem) and need the supplied
context: the target function must use at least one type declared in CONTEXT.
Choose one compact operation. Keep supporting types small and avoid unrelated validation rules.
Design one test input that reaches a specific bug in WRONG. Verify the correct and incorrect results differ
on that input and assert the correct result in TESTS. Keep all six sections concise.

Return exactly these sections:
### TASK
Plain-English behavioral contract: inputs, outputs, ordering, ties, bounds and errors. Do not show the solution.
### CONTEXT
```swift
Supporting declarations only (structs, enums, protocols, errors, extensions). Do NOT implement the target function.
```
### HEADER
```swift
The single top-level target function signature, without a body (it may be generic, throws, async or mutating-free).
```
### SOLUTION
```swift
The complete target function (same signature as HEADER, with body). Private helpers are allowed.
```
### TESTS
```swift
Top-level assert(...) tests of the target function.
```
### WRONG
```swift
A compiling variant of SOLUTION with one behavioral change that fails the specific assertion above.
```"""

BLIND_TEMPLATE = """Independently implement the target function below and independently write tests for it.

### TASK
{task}

### CONTEXT (already declared; do not repeat these declarations)
```swift
{context}
```

### HEADER
```swift
{header}
```

Return exactly these sections:
### SOLUTION
```swift
The complete target function with this exact signature and a body. Private helpers are allowed.
```
### TESTS
```swift
Top-level assert(...) tests of the target function, derived only from the TASK.
```"""


# ---------------------------------------------------------------- prompts and section extraction

def slot(i: int) -> dict:
    """Deterministic topic × domain rotation; attempt i always gets the same spec."""
    return {"index": i, "topic": TOPICS[i % len(TOPICS)], "domain": DOMAINS[(i // len(TOPICS) + i) % len(DOMAINS)]}


def author_messages(spec: dict) -> list[dict[str, str]]:
    prompt = AUTHOR_TEMPLATE.format(domain=spec["domain"], hint=TOPIC_HINTS[spec["topic"]])
    return [{"role": "system", "content": RULES}, {"role": "user", "content": prompt}]


def blind_messages(task: str, context: str, header: str) -> list[dict[str, str]]:
    """The blind verifier sees only the contract: never the author SOLUTION, TESTS or WRONG."""
    prompt = BLIND_TEMPLATE.format(task=task.strip(), context=context.strip(), header=header.strip())
    return [{"role": "system", "content": RULES}, {"role": "user", "content": prompt}]


def split_sections(reply: str) -> dict[str, str]:
    """Map `### NAME` headings to their content. Code sections keep only the first fenced block."""
    marks = list(SECTION_RE.finditer(reply))
    out: dict[str, str] = {}
    for k, m in enumerate(marks):
        name = m.group(1)
        end = marks[k + 1].start() if k + 1 < len(marks) else len(reply)
        body = reply[m.end():end]
        if name in out:
            continue  # first occurrence wins
        if name in CODE_SECTIONS:
            fence = SWIFT_FENCE_RE.search(body) or ANY_FENCE_RE.search(body)
            body = fence.group(1) if fence else body
        out[name] = body.strip()
    return out


def func_name(header: str) -> str | None:
    m = FUNC_NAME_RE.search(header)
    return m.group(1) if m else None


def stub_for(header: str) -> str:
    return f'{header.strip()} {{\n    fatalError("unimplemented")\n}}'


def validate_author(sec: dict[str, str]) -> str | None:
    """Return a rejection reason or None. Shape checks only; Swift validity is the compiler's job."""
    for k in ("TASK", "CONTEXT", "HEADER", "SOLUTION", "TESTS"):
        if not sec.get(k):
            return f"missing_{k.lower()}"
    reason = _validate_solution_tests(sec)
    if reason:
        return reason
    header = sec["HEADER"]
    name = func_name(header)
    if not name or "{" in header or len(FUNC_NAME_RE.findall(header)) != 1:
        return "bad_header"
    if re.search(rf"\bfunc\s+{re.escape(name)}\b", sec["CONTEXT"]):
        return "context_defines_target"
    if any(code_mentions_marker(sec.get(k, "")) for k in SECTIONS):
        return "marker_mention"
    return None


def _validate_solution_tests(sec: dict[str, str]) -> str | None:
    if not sec.get("SOLUTION") or not sec.get("TESTS"):
        return "missing_solution_or_tests"
    if "assert" not in sec["TESTS"]:
        return "tests_without_assert"
    if any(code_mentions_marker(sec[k]) for k in ("SOLUTION", "TESTS")):
        return "marker_mention"
    return None


def validate_blind(sec: dict[str, str], name: str) -> str | None:
    reason = _validate_solution_tests(sec)
    if reason:
        return reason
    if not re.search(rf"\bfunc\s+{re.escape(name)}\b", sec["SOLUTION"]):
        return "blind_missing_target"
    return None


# ---------------------------------------------------------------- execution

class Executor(Protocol):
    def execute(self, source: str, marker: str, runs: int) -> str:
        """Compile once, run `runs` times; return pass | compile_error | fail | timeout."""


def verify(executor: Executor, context: str, solution: str, tests: str, runs: int = 1) -> str:
    marker = new_pass_marker("__SWIFT_UNIT_PASS")
    return executor.execute(assemble_unit_test_swift(solution, tests, context=context, marker=marker), marker, runs)


class DockerExecutor:
    """CompilePool + run_binary on the pinned swift:6.4-bookworm image (`--network none --read-only`)."""

    def __init__(self, workers: int = 4, run_timeout_s: int = 10):
        from eval.sandbox import CompilePool
        self.pool = CompilePool(workers=workers)
        self.run_timeout_s = run_timeout_s

    def __enter__(self) -> "DockerExecutor":
        self.pool.__enter__()
        return self

    def __exit__(self, *exc) -> None:
        self.pool.__exit__(*exc)

    @property
    def image(self) -> str:
        return self.pool.image

    def execute(self, source: str, marker: str, runs: int) -> str:
        from eval.benchmarks import marker_passed
        from eval.sandbox import cleanup_job, run_binary
        res = self.pool.compile(source)
        try:
            if not res.ok:
                return "timeout" if res.timed_out else "compile_error"
            for _ in range(runs):
                r = run_binary(res.job_dir, image=self.pool.image, run_timeout_s=self.run_timeout_s)
                if r.status == "timeout":
                    return "timeout"
                if r.status != "ok" or not marker_passed(r.stdout, marker):
                    return "fail"
            return "pass"
        finally:
            cleanup_job(res.job_dir)


# ---------------------------------------------------------------- rows and screening

def make_rows(rid: str, spec: dict, sec: dict[str, str], *, model: str, train_only: bool) -> tuple[dict, dict]:
    base = {
        "id": rid, "family_id": f"fam_{rid}", "source": SOURCE, "generator_version": VERSION, "model": model,
        "topic": spec["topic"], "domain": spec["domain"], "track": "context_unit", "context_quality": "synth_v2",
        "system": SYSTEM_PROMPT, "user": format_context_prompt(sec["TASK"], sec["CONTEXT"], sec["HEADER"]),
        "context": sec["CONTEXT"], "entrypoint": sec["HEADER"],
        "train_only": train_only, "holdout_eligible": not train_only,
    }
    sft = dict(base, assistant=f"```swift\n{sec['SOLUTION']}\n```")
    rl = dict(base, kind="unit_assert", tests=sec["TESTS"], pass_marker="per_job_secret_v2")
    return sft, rl


Screen = Callable[[dict, dict], list[str]]


class BuilderScreens:
    """Builder schema/marker, HeldOutDedup, detector v2, trainer SFT prefix and training-corpus near-duplicates."""

    def __init__(self):
        from data_gen.dedup import HeldOutDedup
        from data_gen.round4_deepseek_synth import load_prior_v3_index
        self.dedup = HeldOutDedup()
        self.prefix, self.tokenizer_info = builder.real_sft_prefix()
        self.corpus = load_prior_v3_index()
        for prefix in builder.SNAPSHOT_PREFIXES + ("checkpoint15_exercism_full/exercism_train_only",):
            for kind in ("sft", "rl"):
                path = OUT_ROOT / f"{prefix}_{kind}.jsonl"
                rows = builder.read_jsonl(path)
                if not rows:
                    raise RuntimeError(f"empty training corpus {path}")
                for r in rows:
                    self.corpus.add_record(r, label=f"{path.name}:{r.get('id')}")

        for pilot in PRIOR_RUNS:
            prior_ids = json.loads((pilot / "summary.json").read_text())["retained_ids"]
            for kind in ("sft", "rl"):
                rows = builder.read_jsonl(pilot / f"{kind}.jsonl")
                if not prior_ids or [r["id"] for r in rows] != prior_ids:
                    raise RuntimeError(f"{pilot.name} {kind} rows do not match retained IDs")
                for row in rows:
                    self.corpus.add_record(row, label=f"{pilot.name}:{kind}:{row['id']}")

    def __call__(self, sft: dict, rl: dict) -> list[str]:
        v = builder.check_schema([sft], [rl]) + builder.rl_marker_violations([rl])
        if v:
            return v
        v += builder.heldout_dedup_violations([sft], [rl], dedup=self.dedup)[0]
        v += builder.detector_v2_violations([sft], [rl])[0]
        v += self.prefix([sft])[0]
        for row in (sft, rl):
            hit, why = self.corpus.check_record(row)
            if hit:
                v.append(f"{row['id']}: near-duplicate of training corpus {why}")
        return v

    def accept(self, sft: dict, rl: dict) -> None:
        """Index retained rows so later attempts in the same run cannot duplicate them."""
        for row in (sft, rl):
            self.corpus.add_record(row, label=f"synth_v2:{row['id']}")


# ---------------------------------------------------------------- one attempt

@dataclass
class Attempt:
    spec: dict
    status: str = "pending"
    calls: list[dict] = field(default_factory=list)
    checks: dict = field(default_factory=dict)
    sections: dict = field(default_factory=dict)
    blind: dict = field(default_factory=dict)
    issues: list[str] = field(default_factory=list)
    stop: bool = False

    def record(self) -> dict:
        return {"index": self.spec["index"], "topic": self.spec["topic"], "domain": self.spec["domain"],
                "status": self.status, "checks": self.checks, "calls": self.calls, "issues": self.issues[:20],
                "sections": self.sections, "blind": self.blind}


ChatFn = Callable[..., tuple[str, dict]]


def classify_error(e: Exception) -> tuple[str, bool]:
    """(attempt status, stop the run?). Spend cap, off-peak window and uncertain charges stop the run."""
    from data_gen import deepseek_client as api
    if isinstance(e, api.BudgetExceededError):
        return "budget", True
    if isinstance(e, api.OffPeakViolationError):
        return "off_peak", True
    if isinstance(e, api.InvalidUsageError):
        return "invalid_usage", True
    return f"error_{type(e).__name__}", True


def _call(chat: ChatFn, att: Attempt, role: str, messages: list[dict], max_tokens: int, temperature: float,
          model: str, rid: str) -> str:
    reply, usage = chat(model=model, messages=messages, max_tokens=max_tokens, temperature=temperature,
                        role=role, seed_id=rid, root_id=rid, retries=1)
    att.calls.append({"role": role, "cost_usd": usage.get("cost_usd"),
                      "completion_tokens": usage.get("completion_tokens"), "reply": reply})
    return reply


def run_attempt(spec: dict, rid: str, *, chat: ChatFn, executor: Executor, model: str) -> Attempt:
    """Generate and verify one task. Never screens or writes; returns the attempt with sections on success.
    API errors are recorded on the attempt (keeping earlier calls) and flagged `stop` when the run must halt."""
    att = Attempt(spec)
    try:
        _attempt(att, rid, chat=chat, executor=executor, model=model)
    except Exception as e:  # noqa: BLE001 - classified and recorded
        att.status, att.stop = classify_error(e)
        att.issues = [str(e)[:300]]
    return att


def _attempt(att: Attempt, rid: str, *, chat: ChatFn, executor: Executor, model: str) -> Attempt:
    spec = att.spec
    reply = _call(chat, att, "author", author_messages(spec), AUTHOR_MAX_TOKENS, 0.8, model, rid)
    sec = split_sections(reply)
    att.sections = sec
    reason = validate_author(sec)
    if reason:
        att.status = f"reject_{reason}"
        return att
    ctx, sol, tests = sec["CONTEXT"], sec["SOLUTION"], sec["TESTS"]
    att.checks["author"] = verify(executor, ctx, sol, tests, runs=2)
    if att.checks["author"] != "pass":
        att.status = "reject_author_" + att.checks["author"]
        return att
    att.checks["stub"] = verify(executor, ctx, stub_for(sec["HEADER"]), tests)
    if att.checks["stub"] != "fail":
        att.status = "reject_stub_" + att.checks["stub"]
        return att
    if sec.get("WRONG"):
        att.checks["wrong"] = verify(executor, ctx, sec["WRONG"], tests)
        if att.checks["wrong"] != "fail":
            outcome = att.checks["wrong"]
            att.status = "reject_wrong_passes" if outcome == "pass" else "reject_wrong_" + outcome
            return att

    breply = _call(chat, att, "blind", blind_messages(sec["TASK"], ctx, sec["HEADER"]), BLIND_MAX_TOKENS, 0.2,
                   model, rid)
    bsec = split_sections(breply)
    att.blind = {k: bsec.get(k, "") for k in ("SOLUTION", "TESTS")}
    reason = validate_blind(bsec, func_name(sec["HEADER"]) or "")
    if reason:
        att.status = f"reject_{reason}"
        return att
    for name, (s, t, runs) in {"blind_own": (bsec["SOLUTION"], bsec["TESTS"], 2),
                               "author_on_blind_tests": (sol, bsec["TESTS"], 1),
                               "blind_on_author_tests": (bsec["SOLUTION"], tests, 1)}.items():
        att.checks[name] = verify(executor, ctx, s, t, runs=runs)
        if att.checks[name] != "pass":
            att.status = f"reject_{name}_{att.checks[name]}"
            return att
    att.status = "verified"
    return att


# ---------------------------------------------------------------- run loop

@dataclass
class RunConfig:
    out_dir: Path
    count: int
    model: str = "deepseek-flash"
    topics: tuple[str, ...] = TOPICS
    train_only: bool = True
    workers: int = 4
    tag: str = ""
    start_index: int = 0


def plan(cfg: RunConfig) -> list[dict]:
    """Select up to count matching slots starting at the absolute slot index."""
    specs = (slot(i) for i in range(cfg.start_index, cfg.start_index + len(TOPICS) * cfg.count))
    return [s for s in specs if s["topic"] in cfg.topics][:cfg.count]


def check_out_dir(out_dir: Path) -> None:
    o = out_dir.resolve()
    if OUT_ROOT.resolve() not in o.parents:
        raise SystemExit(f"--out-dir must be inside {OUT_ROOT.relative_to(ROOT)}/")
    bad = builder.check_out_dir(out_dir)
    if bad:
        raise SystemExit("; ".join(bad))
    if o.exists() and any(o.iterdir()):
        raise SystemExit(f"--out-dir {out_dir} already exists and is not empty (no resume; pick a new directory)")


def run(cfg: RunConfig, *, chat: ChatFn, executor: Executor, screen: Screen,
        accept: Callable[[dict, dict], None] = lambda s, r: None,
        can_afford: Callable[[list[dict], int], bool] = lambda m, pending: True) -> dict:
    """Attempt waves of `workers` specs in order; write retained rows and every attempt as they finish.
    `can_afford(author_messages, pending)` must say whether one more attempt fits beside `pending` in-flight ones."""
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    specs = plan(cfg)
    tag = cfg.tag or dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d%H%M")
    paths = {k: cfg.out_dir / f"{k}.jsonl" for k in ("sft", "rl", "attempts")}
    files = {k: p.open("x", encoding="utf-8") for k, p in paths.items()}
    statuses: dict[str, int] = {}
    retained: list[str] = []
    consecutive_empty = 0
    stop_reason = "count"
    # Stop new calls (including blind calls in this wave) on any API failure.
    failures = []

    def guarded_chat(**kwargs):
        if failures:
            raise RuntimeError("dispatch stopped after API error")
        try:
            return chat(**kwargs)
        except Exception as exc:
            failures.append(classify_error(exc)[0])
            raise

    try:
        with ThreadPoolExecutor(max_workers=max(1, cfg.workers)) as pool:
            k = 0
            while k < len(specs):
                wave = []
                width = min(max(1, cfg.workers), MAX_CONSECUTIVE_EMPTY - consecutive_empty)
                for spec in specs[k:k + width]:
                    if not can_afford(author_messages(spec), len(wave)):
                        stop_reason = "budget"
                        break
                    rid = f"r4syn2_{tag}_{spec['index']:03d}"
                    wave.append((spec, rid, pool.submit(run_attempt, spec, rid, chat=guarded_chat, executor=executor,
                                                        model=cfg.model)))
                k += len(wave)
                halt = stop_reason == "budget"
                for spec, rid, fut in wave:  # handle results in slot order
                    att = fut.result()
                    if att.stop:
                        halt = True
                        stop_reason = failures[0] if failures else att.status
                    if att.status == "verified":
                        sft, rl = make_rows(rid, spec, att.sections, model=cfg.model, train_only=cfg.train_only)
                        att.issues = screen(sft, rl)
                        if att.issues:
                            att.status = "reject_screen"
                        else:
                            att.status = "retained"
                            accept(sft, rl)
                            retained.append(rid)
                            for kind, row in (("sft", sft), ("rl", rl)):
                                files[kind].write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                    statuses[att.status] = statuses.get(att.status, 0) + 1
                    consecutive_empty = 0 if att.status == "retained" else consecutive_empty + 1
                    files["attempts"].write(json.dumps(dict(att.record(), id=rid), ensure_ascii=False) + "\n")
                    for f in files.values():
                        f.flush()
                if halt:
                    break
                if consecutive_empty >= MAX_CONSECUTIVE_EMPTY:
                    stop_reason = "no_yield"
                    break
    finally:
        for f in files.values():
            f.close()
    attempts = sum(statuses.values())
    return {"version": VERSION, "model": cfg.model, "tag": tag, "attempts": attempts, "planned": len(specs),
            "retained": len(retained), "retention": round(len(retained) / attempts, 4) if attempts else 0.0,
            "statuses": dict(sorted(statuses.items())), "stop_reason": stop_reason, "retained_ids": retained,
            "train_only": cfg.train_only, "topics": list(cfg.topics)}


# ---------------------------------------------------------------- CLI

def attempt_worst_case_usd(model: str, author: list[dict]) -> float:
    """Author + blind at 0% cache hit and full max_tokens. The blind prompt is the fixed rules/template (bounded by
    the author prompt) plus TASK/CONTEXT/HEADER copied from an author reply of at most AUTHOR_MAX_TOKENS."""
    from data_gen import deepseek_client as api
    bound = api.max_prompt_tokens_bound(author)
    return (api.estimate_worst_case_request_cost_usd(model, author, AUTHOR_MAX_TOKENS)
            + api.estimate_cost_usd(model, 0, bound + AUTHOR_MAX_TOKENS, BLIND_MAX_TOKENS))


def dry_run(cfg: RunConfig) -> dict:
    """$0: render every author prompt and one blind prompt; schema-check placeholder rows. No key, no API, no Docker."""
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    specs = plan(cfg)
    placeholder = {"TASK": "placeholder task", "CONTEXT": "struct P {}", "HEADER": "func f(_ p: P) -> Int",
                   "SOLUTION": "func f(_ p: P) -> Int { 0 }", "TESTS": "assert(f(P()) == 0)"}
    sft, rl = make_rows("r4syn2_dryrun_000", specs[0], placeholder, model=cfg.model, train_only=cfg.train_only)
    blind = blind_messages(placeholder["TASK"], placeholder["CONTEXT"], placeholder["HEADER"])
    with (cfg.out_dir / "dry_run_prompts.jsonl").open("x", encoding="utf-8") as f:
        for spec in specs:
            f.write(json.dumps({"spec": spec, "messages": author_messages(spec)}, ensure_ascii=False) + "\n")
        f.write(json.dumps({"spec": "blind_example", "messages": blind}, ensure_ascii=False) + "\n")
    issues = builder.check_schema([sft], [rl]) + builder.rl_marker_violations([rl])
    return {"version": VERSION, "dry_run": True, "planned": len(specs), "schema_issues": issues,
            "topics": dict(sorted({t: sum(s["topic"] == t for s in specs) for t in cfg.topics}.items())),
            "usd_spent": 0.0}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model", choices=MODELS, default="deepseek-flash")
    ap.add_argument("--start-index", type=int, default=0, help="first absolute slot index")
    ap.add_argument("--count", type=int, default=50, help="maximum attempts")
    ap.add_argument("--max-usd", type=float, default=0.50, help="spend cap for this run")
    ap.add_argument("--prior-spend-usd", type=float, default=None,
                    help="cumulative Round 4 spend before this run (required for live runs)")
    ap.add_argument("--cumulative-cap-usd", type=float, default=5.0)
    ap.add_argument("--topics", default=",".join(TOPICS))
    ap.add_argument("--off-peak-only", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--train-only", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    topics = tuple(t.strip() for t in a.topics.split(",") if t.strip())
    if not topics or set(topics) - set(TOPICS):
        ap.error(f"--topics must be a subset of {TOPICS}")
    if a.start_index < 0:
        ap.error("--start-index must be nonnegative")
    if a.count < 1:
        ap.error("--count must be positive")
    check_out_dir(a.out_dir)
    cfg = RunConfig(a.out_dir, a.count, a.model, topics, a.train_only, a.workers, start_index=a.start_index)
    if a.dry_run:
        summary = dry_run(cfg)
    else:
        if a.prior_spend_usd is None:
            ap.error("--prior-spend-usd is required for live runs (cumulative cap guard)")
        cap = min(a.max_usd, a.cumulative_cap_usd - a.prior_spend_usd)
        if cap <= 0:
            raise SystemExit(f"no headroom: prior ${a.prior_spend_usd} vs cumulative cap ${a.cumulative_cap_usd}")
        from data_gen.deepseek_client import DeepSeekClient
        client = DeepSeekClient(max_budget_usd=cap, off_peak_only=a.off_peak_only,
                                budget_state_path=a.out_dir / "budget_state.json",
                                call_log_path=a.out_dir / "api_calls.jsonl")
        client.check_gates()  # fail before Docker/tokenizer setup when off-peak or capped
        screens = BuilderScreens()

        def afford(messages: list[dict], pending: int) -> bool:
            return client.remaining_budget_usd() >= (pending + 1) * attempt_worst_case_usd(a.model, messages)

        started = dt.datetime.now(dt.timezone.utc).isoformat()
        with DockerExecutor(workers=a.workers) as ex:
            summary = run(cfg, chat=client.chat, executor=ex, screen=screens, accept=screens.accept,
                          can_afford=afford)
            summary["image"] = ex.image
        spent = client.usage.usd_spent
        summary.update(started_utc=started, finished_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                       run_cap_usd=cap, usd_spent=round(spent, 9), api=client.usage.to_dict(),
                       usage_by_role=client.usage_by_role, prior_spend_usd=a.prior_spend_usd,
                       cumulative_spend_usd=round(a.prior_spend_usd + spent, 9),
                       off_peak_only=a.off_peak_only, sft_tokenizer=screens.tokenizer_info)
    summary["start_index"] = cfg.start_index
    (a.out_dir / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "retained_ids"}, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
