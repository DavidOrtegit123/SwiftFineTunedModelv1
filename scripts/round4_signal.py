"""One-shot, training-only Design A reward diagnostic. No optimizer or host Swift backend."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from eval import sandbox
from eval.benchmarks import code_mentions_marker, extract_code, marker_passed, new_pass_marker
from scripts import round4_dev_generate as gen
from scripts.colab_phase1_data import assemble_unit_test_swift, FLAGS_SWIFT5
from scripts.colab_round2_data import has_redeclaration

ROOT = gen.REPO / "data/synth/round4/design_a_private"
OUT = ROOT / "signal_v1"
MODEL = ROOT / "dev_eval/control"
IMAGE = "swift@sha256:ba9cf5581a1e3995eea88826033863114e2dbca8c0e7f6af1988d7cbb3fdce40"
DATA = "884d6159fd2e9de4bbac48bd1e4510e999de10b18b74767f9ea4820ae56800c9"
PLAN = "57b82f994829ee74360669ebf9d5b5bd1b84be1f8562bc354f25ea84da4c3793"
CONTROL = "95a05cfe11d1bf11c4c4aba6867641d721f0eb97df4b5aecbe43b8543c9633c2"


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def select():
    raw = (ROOT / "dataset/rl_problems.jsonl").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == DATA, "training export changed")
    quota = {("algo_unit", "exercism_swift"): 9, ("algo_unit", "r4_deepseek_algo_boundaries"): 3,
             ("context_unit", "exercism_swift"): 2, ("context_unit", "deepseek_context_synth_v2"): 5,
             ("context_unit", "other"): 1}
    rows = list(map(json.loads, raw.splitlines()))
    selected, seen = [], set()
    for row in sorted(rows, key=lambda r: hashlib.sha256(("r4-signal-v1:" + r["id"]).encode()).digest()):
        k = row["track"], row["source"]
        if k not in quota:
            k = row["track"], "other"
        if quota[k] and row["family_id"] not in seen:
            selected.append(row)
            seen.add(row["family_id"])
            quota[k] -= 1
    digest = hashlib.sha256("\n".join(x["id"] for x in selected).encode()).hexdigest()
    require(len(rows) == 187 and len(seen) == 20 and digest == PLAN, "pilot selection mismatch")
    require(all(x["kind"] == "unit_assert" and x["tests"].strip() for x in selected), "invalid tests")
    return selected


def score(pool, row, text):
    """Mirror colab_phase3_grpo.score_rollout with mandatory Docker execution."""
    require(type(pool) is sandbox.CompilePool and pool.image == IMAGE, "unapproved backend")
    code = extract_code(text)
    ctx = row.get("context", "")
    if not code.strip():
        return -0.15, "empty", "skipped"
    if ctx and has_redeclaration(ctx, code):
        return -0.25, "redeclaration", "skipped"
    if code_mentions_marker(code):
        return -0.25, "marker_in_code", "skipped"
    marker = new_pass_marker()
    source = assemble_unit_test_swift(code, row["tests"], context=ctx, marker=marker)
    comp = pool.compile(source, flags=FLAGS_SWIFT5)
    try:
        if not comp.ok:
            require(comp.timed_out or comp.swift_error, "unexpected compiler failure")
            return (0.0 if "```" in text else -0.05), "compile_error", (
                "compile_timeout" if comp.timed_out else
                "compile_error" if "error:" in comp.stderr else "truncated_diagnostic")
        run = sandbox.run_binary(comp.job_dir, image=IMAGE, run_timeout_s=5)
        require(run.status != "error", "Docker execution failed")
        if run.status == "ok" and marker_passed(run.stdout, marker):
            return 1.0, "pass", "ok"
        return 0.15, "compiled_only", run.status
    finally:
        sandbox.cleanup_job(comp.job_dir)


def summarize(groups):
    stats = {}
    require(len(groups) == 20, "incomplete groups")
    for group in groups:
        t = group["track"]
        c = stats.setdefault(t, Counter())
        samples = group["samples"]
        require(len(samples) == 8, "incomplete draws")
        n = sum(x["status"] == "pass" for x in samples)
        f = sum(x["status"] == "compiled_only" for x in samples)
        active = len({x["reward"] for x in samples}) > 1
        c["groups"] += 1
        c["active"] += active
        c["passes"] += n
        c["compiled"] += n + f
        c["unique_within_group"] += len({x["text"] for x in samples})
        c["truncated"] += sum(x["finish"] == "length" for x in samples)
        c.update(x["execution"] for x in samples)
        c.update("status_" + x["status"] for x in samples)
        if n == 8:
            c["all_pass"] += 1
        elif n:
            c["mixed_pass"] += 1
            c["pass_and_compiled_failure"] += bool(f)
        else:
            c["zero_pass"] += 1
            c["mixed_compile" if 0 < f < 8 else "penalties" if active else "constant"] += 1
    return stats


def generate_group(model, tok, row, config, deadline):
    """One cached batch per prompt. Independent CPU random streams per sample."""
    import torch
    from transformers.generation.logits_process import TopPLogitsWarper
    seeds = [gen.task_seed(42, row["id"], i) for i in range(8)]
    rngs = [torch.Generator().manual_seed(s) for s in seeds]
    ids = gen.render_prompt_ids(tok, row, "off")
    cur = torch.tensor([ids] * 8, device="mps")
    cache = None
    draws = [[] for _ in seeds]
    nucleus = TopPLogitsWarper(config.top_p)
    with torch.inference_mode():
        for _ in range(config.max_new_tokens):
            require(time.monotonic() < deadline, "pilot deadline")
            out = model(input_ids=cur, cache=cache, use_cache=True, logits_to_keep=1)
            cache = out.cache
            # Keep all ties at the top-k boundary, then apply HF nucleus filtering.
            scores = out.logits[:, -1].cpu().float() / config.temperature
            vals, idx = scores.topk(128)
            cutoff = vals[:, config.top_k - 1:config.top_k]
            if (vals[:, -1:] == cutoff).any():
                vals = scores.masked_fill(scores < cutoff, -torch.inf)
                idx = None
            else:
                vals = vals.masked_fill(vals < cutoff, -torch.inf)
            probs = nucleus(None, vals).softmax(-1)
            tokens = []
            for i, seq in enumerate(draws):
                token = config.eos_token_id
                if not seq or seq[-1] != token:
                    pos = int(torch.multinomial(probs[i], 1, generator=rngs[i]))
                    token = int(idx[i, pos]) if idx is not None else pos
                    seq.append(token)
                tokens.append(token)
            if all(t == config.eos_token_id for t in tokens):
                break
            cur = torch.tensor(tokens, device="mps")[:, None]
    return [dict(seed=s, text=tok.decode(seq, skip_special_tokens=True), tokens=len(seq),
                 finish="eos" if seq[-1] == config.eos_token_id else "length") for s, seq in zip(seeds, draws)]


def main():
    import torch
    import transformers
    os.umask(0o077)
    start = time.monotonic()
    deadline = start + 5400
    rows = select()
    log = OUT / "groups.jsonl"
    settings = OUT / "settings.json"
    require(not OUT.is_symlink(), "unexpected output location")
    offset = 0
    if OUT.exists():
        # One approved recovery only. Bind the seven complete groups and original clock.
        require(gen.sha256_file(log) == "5946bfe6f859f3a9a48458a32c717f3ebb86e7a1fdb9974332c87eb9c1e0ea9b"
                and gen.sha256_file(settings) == "da3f7a4eef5864126f3fe714d87dd45ccf50982bf054219cc0563d33c45d7a9b",
                "unexpected prior run")
        require(not (OUT / "draws-08.json").exists(), "recovery already used")
        offset = 7
        deadline -= max(0, time.time() - settings.stat().st_mtime) + 30
    meta = json.loads((ROOT / "dev_eval/control.jsonl.meta.json").read_text())
    require(meta.pop("fingerprint") == gen.fingerprint(meta) == CONTROL, "control identity")
    require(gen.model_dir_hashes(MODEL) == meta["model_files_sha256"], "control files changed")
    subprocess.run(["docker", "image", "inspect", IMAGE], check=True, capture_output=True)
    torch.set_num_threads(2)
    tok, model = gen.load_model(MODEL, "bf16", torch.device("mps"))
    config, _ = model._prepare_generation_config(None, do_sample=True, temperature=0.8, top_p=0.95,
        max_new_tokens=768, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    require(config.top_k == 50 and config.repetition_penalty == 1 and tok.eos_token_id == 151645,
            "unexpected generation defaults")
    info = dict(config=config.to_dict(), control=CONTROL, data=DATA, plan=PLAN, image=IMAGE,
                torch=torch.__version__, transformers=transformers.__version__)
    if offset:
        require(json.loads(settings.read_text()) == json.loads(json.dumps(info)), "changed settings")
    else:
        OUT.mkdir(mode=0o700)
        settings.write_text(json.dumps(info, indent=2))
    print("Bound control, training-only plan and Docker image. Completed groups:", offset)
    with log.open("a" if offset else "x") as f, sandbox.CompilePool(4, IMAGE, 60) as pool, ThreadPoolExecutor(4) as ex:
        for j, row in enumerate(rows[offset:], offset + 1):
            samples = generate_group(model, tok, row, config, deadline)
            with (OUT / f"draws-{j:02}.json").open("x") as checkpoint:
                json.dump(samples, checkpoint)
            require(time.monotonic() + 150 < deadline, "insufficient scoring time")
            for sample, result in zip(samples, ex.map(lambda x: score(pool, row, x["text"]), samples), strict=True):
                sample["reward"], sample["status"], sample["execution"] = result
            f.write(json.dumps(dict(id=row["id"], track=row["track"], samples=samples)) + "\n")
            f.flush()
            print(j * 8, "of 160 saved", round(time.monotonic()-start, 1), "seconds")
    active = subprocess.check_output(["docker", "ps", "--format", "{{.Names}}"], text=True).splitlines()
    require(not set(active).intersection(pool.names), "workers still running")
    groups = list(map(json.loads, (OUT / "groups.jsonl").read_text().splitlines()))
    require([g["id"] for g in groups] == [r["id"] for r in rows], "coverage mismatch")
    stats = summarize(groups)
    (OUT / "summary.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
