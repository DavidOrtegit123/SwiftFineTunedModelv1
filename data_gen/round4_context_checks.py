"""Checks for the 1214 context pilot. No teacher client or dataset export."""
from __future__ import annotations

import re
import secrets
from pathlib import Path

from data_gen import round4_dataset_builder as builder
from data_gen import round4_overlap_screen as screen
from data_gen.round4_batch10_gate import check_parsed_task_v2
from data_gen.round4_quality_gate import _find_matching_delim, _strip_comments_and_strings as masked
from data_gen.round4_deepseek_synth import load_prior_v3_index
from eval.benchmarks import SYSTEM_PROMPT, code_mentions_marker, new_pass_marker
from eval.sandbox import CompilePool, cleanup_job, run_binary
from scripts.colab_phase1_data import assemble_unit_test_swift
from scripts.colab_round2_data import format_context_prompt

ROOT = Path("data/synth/round4")
IMAGE = "swift:6.4-bookworm"
DECL = re.compile(r"\b(?:struct|enum|class|actor|protocol|typealias)\s+(\w+)")
FORBIDDEN = re.compile(
    r"\b(?:import|exit|fatalError|abort|sleep|usleep|Dispatch\w*|Thread|Timer|Date|"
    r"Process|FileManager|URLSession|print|TaskGroup|withTaskGroup|withThrowingTaskGroup|"
    r"unsafeBitCast|Task\s*\.\s*detached|async\s+let)\b|#|\bTask\s*(?![.\w])"
)


class Reject(ValueError):
    """Candidate failure, distinct from an infrastructure stop."""


def require(ok, why):
    if not ok:
        raise Reject(why)


def contract(obj):
    require(isinstance(obj, dict) and all(isinstance(obj.get(k), str) and obj[k].strip()
            for k in ("task", "context", "signature")), "contract fields")
    task, ctx, sig = (obj[k].strip() for k in ("task", "context", "signature"))
    names = DECL.findall(masked(ctx))
    fn = re.fullmatch(r"(?:internal )?func ([a-zA-Z_]\w*)(?:<[^{};\n]+>)?\([^{};\n]*\)[^{};\n]*", sig)
    require(fn and names and len(set(names)) == len(names) and fn[1] not in names, "ownership")
    require(not re.search(r"\b(?:public|open|private|fileprivate|extension)\b", masked(ctx+" "+sig))
            and not re.search(rf"\bfunc\s+{fn[1]}\b", masked(ctx)), "visibility or supplied API")
    require(any(re.search(rf"\b{n}\b", sig) for n in names
                if not re.search(rf"enum\s+{n}\s*:[^{{]*\bError\b", ctx)), "thin context")
    require(not re.search(r"\b(?:define|declare|create|implement|provide)\s+(?:an? |the )?"
                          r"(?:struct|class|actor|enum|protocol|typealias)\b", task, re.I), "ownership prose")
    require(not code_mentions_marker(str(obj)) and not FORBIDDEN.search(masked(ctx+"\n"+sig)),
            "unsafe contract")
    return dict(task=task, context=ctx, signature=sig, supplied=names, forbidden_redeclarations=names,
                allowed_submission=sig, name=fn[1])


def case_code(case):
    """Inspect the final assertion inside an optional single enclosing Swift do block."""
    code = masked(case).strip()
    wrapper = re.match(r"do\s*\{", code)
    if wrapper and _find_matching_delim(code, wrapper.end()-1, "{", "}") == len(code)-1:
        return code[wrapper.end():-1].strip()
    return code


def materialize(c, obj):
    require(isinstance(obj, dict) and isinstance(obj.get("body"), str), "missing body")
    cases = obj.get("cases")
    require(isinstance(cases, list) and 3 <= len(cases) <= 6 and
            all(isinstance(x, str) for x in cases) and len(set(cases)) == len(cases), "cases")
    tests = "\n".join("do {\n"+x+"\n}" for x in cases)
    solution = c["signature"]+" {\n"+obj["body"]+"\n}"
    for part in [obj["body"], *cases]:
        code = masked(part)
        require(not FORBIDDEN.search(code) and not code_mentions_marker(part)
                and not DECL.search(code) and not re.search(r"\b(?:func|extension)\b", code),
                "unjoined task, unsafe operation or extra declaration")
        depth = 0
        for ch in code:
            depth += (ch == "{") - (ch == "}")
            require(depth >= 0, "scope escape")
        require(depth == 0, "scope imbalance")
    for case in cases:
        code = case_code(case)
        require(re.search(rf"\b{c['name']}\s*\(", code) and
                re.search(r"(?:^|\n)\s*assert\s*\([^\n]*\)\s*$", code)
                and not re.search(r"assert\s*\([^\n]*\b(?:await|try)\b", code), "case shape")
    prompt = format_context_prompt(c["task"], c["context"], c["signature"])
    gate = check_parsed_task_v2(track="context_unit", task=c["task"], context=c["context"],
                                entrypoint=c["signature"], solution=solution, tests=tests, user_prompt=prompt)
    require(gate.status != "reject" and "contradictory_declaration_ownership" not in gate.defect_classes,
            "quality "+str(gate.defect_classes))
    return solution, tests, gate.defect_classes


def views(rid, c, solution, tests):
    base = dict(id=rid, family_id="fam_"+rid, source="deepseek-flash-1214-pilot", train_only=False,
                holdout_eligible=False, system=SYSTEM_PROMPT, context=c["context"], track="context_unit",
                user=format_context_prompt(c["task"], c["context"], c["signature"]))
    return [dict(base, assistant=f"```swift\n{solution}\n```"), dict(base, kind="unit_assert", tests=tests)]


def history():
    index = load_prior_v3_index()
    paths = [screen.EXPORTS / f"{sp}.jsonl" for sp in screen.SPLITS]
    paths += [ROOT / f"{prefix}_{kind}.jsonl" for prefix in builder.SNAPSHOT_PREFIXES +
              ("checkpoint15_exercism_full/exercism_train_only",) for kind in ("sft", "rl")]
    for path in paths:
        rows = builder.read_jsonl(path)
        if not rows:
            raise RuntimeError(f"empty corpus {path}")
        for r in rows:
            index.add_record(r, label=f"{path.name}:{r.get('id')}")
    return index


def screen_pair(pair, index, tokenizer):
    s, r = pair
    for row in pair:
        hit, why = index.check_record(row)
        require(not hit, "duplicate "+str(why))
    issues = builder.check_schema([s], [r]) + builder.rl_marker_violations([r])
    issues += builder.heldout_dedup_violations([s], [r])[0]
    issues += builder.detector_v2_violations([s], [r])[0]
    lengths, tokens = builder.sft_prefix_violations([s], tokenizer)
    require(not issues and not lengths, "restricted "+str(issues+lengths))
    return tokens[s["id"]]


def instrument(case, token):
    """Record a Boolean instead of trapping. Still execute all remaining cases."""
    code = masked(case)
    hits = list(re.finditer(r"(?m)(?:^|\{)[ \t]*(assert)\s*\(", code))
    require(len(code) == len(case) and len(hits) == 1 and
            len(re.findall(r"\bassert\b", code)) == 1, "control assertion shape")
    start, end = hits[0].span(1)
    name = "record_" + token
    helper = (f'func {name}(_ value: @autoclosure () -> Bool, '
              '_ message: @autoclosure () -> String = "") {\n'
              f'    Swift.print(value() ? "{token}:true" : "{token}:false")\n}}\n')
    return helper + case[:start] + name + case[end:]


def run_cases(pool, ctx, solution, cases, *, control=None):
    """For stub controls supply only the signature. Never infer a mismatch from a crash."""
    require(control in (None, "wrong", "stub") and cases, "control mode")
    markers = [secrets.token_hex(16) for _ in cases]
    marker = new_pass_marker("__SWIFT_UNIT_PASS")
    stub = "stub_" + secrets.token_hex(16)
    if control == "stub":
        solution += ' { Swift.fatalError("' + stub + '") }'
    blocks = []
    for case, token in zip(cases, markers):
        if control == "wrong":
            case = instrument(case, token)
        blocks.append('do {\n'+case+'\n}\nSwift.print("'+token+'")')
    src = assemble_unit_test_swift(solution, "\n".join(blocks), context=ctx, marker=marker)
    result = pool.compile(src)
    try:
        if result.timed_out or (not result.ok and "error:" not in result.stderr):
            raise RuntimeError("compiler infrastructure failure")
        diagnostic = result.stderr
        for secret in [marker, stub, *markers]:
            diagnostic = diagnostic.replace(secret, "<marker>")
        require(result.ok, "compile error: "+diagnostic[:450])
        previous = None
        for _ in range(2):
            run = run_binary(result.job_dir, image=pool.image)
            if run.status not in ("ok", "nonzero"):
                raise RuntimeError("sandbox "+run.status)
            if control == "stub":
                require(run.status == "nonzero" and not run.stdout and
                        "Fatal error: "+stub in run.stderr, "missing stub trap")
                continue
            require(run.status == "ok", "unexpected trap or nonzero exit")
            lines = run.stdout.splitlines()
            if control == "wrong":
                require(lines[1:-2:2] == markers and lines[-2:] == ["", marker]
                        and len(lines) == 2*len(markers)+2, "missing control markers")
                outcomes = lines[:-2:2]
                require(all(v in (m+":true", m+":false") for m, v in zip(markers, outcomes))
                        and any(v.endswith(":false") for v in outcomes), "weak control")
                require(previous is None or previous == outcomes, "unstable control")
                previous = outcomes
            else:
                require(lines == markers+["", marker], "missing case marker")
    finally:
        cleanup_job(result.job_dir)


def probe():
    # Infrastructure-only fixtures, never passed to a teacher or included in a dataset.
    with CompilePool(1, image=IMAGE) as pool:
        run_cases(pool, "enum Fixture { @TaskLocal static var flag = false }", "", [
            """let observed = await Fixture.$flag.withValue(true) { await Task.yield(); return Fixture.flag }
assert(observed && !Fixture.flag)""",
            """let cancelled = await withUnsafeCurrentTask { task in task?.cancel(); return Task.isCancelled }
assert(cancelled)""",
            """let (_, writer) = AsyncStream<Int>.makeStream(bufferingPolicy: .bufferingNewest(1))
writer.finish()
guard case .terminated = writer.yield(0) else { fatalError() }"""])
        run_cases(pool, "", "", ["await Task.yield()\nassert(false)"], control="wrong")
