"""Second step of the DeepSeek judge: each row is compared only with its own short list (configs/round6_judge_trial_2.json).

    uv run --offline --no-sync --with torch --with transformers python -m scripts.round6_judge_pairs lists   # local, free
    uv run --offline --no-sync python -m scripts.round6_judge_pairs try [--version N]                        # paid, off-peak only
    uv run --offline --no-sync python -m scripts.round6_judge_pairs test                                     # paid, once
    uv run --offline --no-sync python -m scripts.round6_judge_pairs score --part {try,test} --rule {two,either}

Step one is the frozen version two of scripts/round6_judge.py. The same limits hold: no label, id, answer or private test is
sent, and nothing the judge writes becomes training data.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from data_gen.dedup import file_sha256
from data_gen.round6_source import read_jsonl, write_private
from scripts import round6_judge as rj

CONFIG = rj.REPO / "configs/round6_judge_trial_2.json"
OUT = rj.REPO / "data/synth/round6/judge_trial_2"
STEP_ONE = {"try": rj.OUT / "try_v2.jsonl", "test": rj.OUT / "test.jsonl"}
EMBEDDER, NEAREST, MAX_TOKENS, COST_LIMIT = "models--BAAI--bge-base-en-v1.5", 7, 700, 2.20

INSTRUCTIONS = """You get one programming task and a short list of candidate benchmark tasks. Compare the task with each candidate, one at a time.

Grades:
- same: a correct answer to one is a correct answer to the other after small changes in form. Ignore the story, the names, the output format, letter case, whether the data comes as an array, a set, a dictionary, tuples or text, and limits on how to write it, such as "recursively", "without loops", "in O(n)" or "with threads".
- variant: the same core problem with exactly one changed boundary, direction or rule. For example largest instead of smallest, first n instead of up to n, the inverse operation, a fixed value instead of a parameter, or one extra filter.
- different: everything else, also when two or more things change, or when the candidate is only a small part of the task, such as a parity check, a uniqueness check or a lookup inside a larger job.

Benchmark descriptions are short and sometimes vague. Use the example to see what they compute.

Answer with these lines and nothing else:
core: the core operation of the task without its story, in at most 12 words
then one line for every candidate, in the given order:
CODE | the difference, in at most 5 words | grade"""


def short_list(named: list[str], nearest: list[str]) -> list[str]:
    return list(dict.fromkeys([*named, *nearest]))


def summaries(saved: list[dict]) -> dict[str, str]:
    """Row id -> the core operation that step one wrote for it."""
    out = {}
    for a in saved:
        said = dict(re.findall(r"(?m)^\s*\[(\d+)\] ?([^|\n]*)", a["reply"]))
        out |= {i: said.get(str(n), "").strip() for n, i in enumerate(a["ids"], 1)}
    return out


def brief(line: str) -> str:
    """A benchmark line without its signature and with at most one example, to keep the call short."""
    text = re.split(r" >>> | func | \| ", line)[0]
    if len(text) < 40:
        return line[:250]
    example = re.search(r" (?:>>>|\|) (.*?)(?= >>> | func |$)", line)
    return text[:170] + (f" | {example.group(1)[:80]}" if example else "")


def pair_prompt(row: dict, codes: list[str], lines: dict[str, str]) -> str:
    return f"Task:\n{rj.user_prompt([row])[4:]}\n\nCandidates:\n" + "\n".join(lines[c] for c in codes)


def parse_pairs(reply: str, codes: list[str]) -> list[tuple[str, str]] | None:
    """The grade of every candidate, or None if one is missing or graded twice."""
    got = [(c, g) for c, g in re.findall(r"(?m)^\s*([HMS]\d+)\b.*\|\s*(same|variant|different)\b", reply) if c in codes]
    return got if Counter(c for c, _ in got) == Counter(codes) else None


def combine(one: dict[str, list], two: dict[str, list], rule: str) -> dict[str, list]:
    return two if rule == "two" else {i: [*two.get(i, []), *one.get(i, [])] for i in {**one, **two}}


def ask(rows: list[dict], lists: dict[str, list[str]], lines: dict[str, str], path: Path, client, workers: int = 8) -> str | None:
    """One call per row, appended as it arrives. A restart asks only for the missing rows. Returns why it stopped, or None."""
    done = {a["id"] for a in (read_jsonl(path) if path.exists() else [])}
    lock, stop = threading.Lock(), []

    def one(row: dict) -> None:
        if stop:
            return
        try:
            reply, usage = client.chat(model=rj.MODEL, temperature=0.0, max_tokens=MAX_TOKENS, role="round6_judge_pairs", seed_id=row["id"],
                                       messages=[{"role": "system", "content": INSTRUCTIONS},
                                                 {"role": "user", "content": pair_prompt(row, lists[row["id"]], lines)}])
        except Exception as e:  # the cap, peak hours, a broken bill or four failed transports: stop and report
            stop.append(f"{type(e).__name__}: {e}")
            return
        with lock, open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"id": row["id"], "found": parse_pairs(reply, lists[row["id"]]), "reply": reply, **usage}, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, [r for r in sorted(rows, key=lambda r: r["id"]) if r["id"] not in done]))
    return stop[0] if stop else None


def _embed(texts: list[str]):
    import torch
    from transformers import AutoModel, AutoTokenizer
    folder = glob.glob(os.path.expanduser(f"~/.cache/huggingface/hub/{EMBEDDER}/snapshots/*/"))[0]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModel.from_pretrained(folder, local_files_only=True, use_safetensors=True).to(device).eval()
    parts = []
    with torch.no_grad():
        for i in range(0, len(texts), 64):
            batch = tok(texts[i:i + 64], padding=True, truncation=True, max_length=192, return_tensors="pt").to(device)
            parts.append(torch.nn.functional.normalize(model(**batch).last_hidden_state[:, 0].float(), dim=-1).cpu())
    return torch.cat(parts)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["lists", "try", "test", "score"])
    ap.add_argument("--part", choices=["try", "test"], default="test")
    ap.add_argument("--rule", choices=["two", "either"], default="two")
    ap.add_argument("--skip-variants", action="store_true", help="`try` only: leave out the variants, which decide no mark")
    ap.add_argument("--version", type=int, default=1, help="prompt version, for the answer file of `try`")
    a = ap.parse_args()
    tasks = rj.benchmarks()
    if a.step == "lists":
        codes, bench = list(tasks), _embed([line.split(" ", 1)[1][:600] for _, line in tasks.values()])
        for part, path in STEP_ONE.items():
            saved = read_jsonl(path)
            named, said = {i: [c for c, _ in v] for s in saved for i, v in s["found"].items()}, summaries(saved)
            ids = sorted(said)
            near = (_embed([said[i] or "none" for i in ids]) @ bench.T).topk(NEAREST).indices.tolist()
            out = {i: short_list(named.get(i, []), [codes[j] for j in js]) for i, js in zip(ids, near)}
            write_private(OUT / f"lists_{part}_{NEAREST}.json", text := json.dumps(out) + "\n")
            print(part, len(out), "rows,", round(sum(map(len, out.values())) / len(out), 1), "candidates each,", hashlib.sha256(text.encode()).hexdigest())
        return
    part = a.part if a.step == "score" else a.step
    truth = json.loads((rj.OUT / "parts.json").read_text())[part]
    path = OUT / (f"try_v{a.version}.jsonl" if part == "try" else "test.jsonl")
    if a.step == "score":
        first, second = read_jsonl(STEP_ONE[part]), read_jsonl(path)
        name = lambda v: [(tasks[c][0], grade) for c, grade in v]
        one = {i: name(v) for s in first for i, v in s["found"].items()}
        two = {s["id"]: name(s["found"]) for s in second if s["found"] is not None}
        usd = sum(s["cost_usd"] for s in [*first, *second])
        print(json.dumps({"rule": a.rule, "no_answer_in_step_two": len(truth) - len(two),
                          **rj.score(truth, combine(one, two, a.rule), usd, len(read_jsonl(rj.BUILD / "clean2/new.jsonl")), COST_LIMIT)}, indent=1))
        return
    lists = json.loads((OUT / f"lists_{part}_{NEAREST}.json").read_text())
    rows = [r for d in rj.batch_dirs() for r in read_jsonl(d / "kept.jsonl") if r["id"] in truth]
    if {r["id"] for r in rows} != set(lists):
        raise SystemExit("the short lists do not match the rows")
    if a.skip_variants and part == "try":
        rows = [r for r in rows if truth[r["id"]]["label"] != "variant"]
    client = rj.Client(max_budget_usd=json.loads(CONFIG.read_text())["cost"]["usd_cap"], budget_state_path=OUT / "usage.json",
                       call_log_path=OUT / "calls.jsonl")
    why = ask(rows, lists, {c: brief(line) for c, (_, line) in tasks.items()}, path, client)
    print(json.dumps({"answers": len(read_jsonl(path)) if path.exists() else 0, "stopped": why, "usage": client.usage.to_dict(),
                      "prompt_sha256": hashlib.sha256(INSTRUCTIONS.encode()).hexdigest(), "code_sha256": file_sha256(Path(__file__))}))


if __name__ == "__main__":
    main()
