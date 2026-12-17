"""Round 4 Design A private-dev generation: one local model, the frozen decoding policy, paired per-task seeds.

Generates completions for the 50 canonical private_dev representatives (from `eval.round4_design_a_dev`) under the
frozen Design A config's `decoding.private_dev` policy. It never compiles or runs Swift; scoring happens separately
in the Docker sandbox (`python -m eval.round4_eval_v2 score-dev`).

* **Offline.** `HF_HUB_OFFLINE=1` and `local_files_only=True`; no remote code. The model directory is hashed
  (`*.safetensors`, config and tokenizer files) and the hashes go into the run metadata. `--expect-model-sha256`
  refuses a mismatched `model.safetensors`.
* **Decoding is explicit.** A small sampling loop applies exactly temperature, top-p, top-k (0 = off) and the token
  limit from the config. The model's own `generation_config.json` (repetition penalty, top-k 20, ...) is never used.
* **Paired seeds.** Each (decoding seed, task, sample) gets its own CPU `torch.Generator` seeded from a SHA-256 of
  those three values, identical across models, so arms draw common random numbers and a resumed run is exact.
  Sampling happens on CPU in float32; only the logits come from the model's device.
* **Private, append-only output.** Completions JSONL (0600, git-ignored or outside the repo, never overwritten) plus
  `<out>.meta.json` written once at the start. `--resume` continues only with an identical fingerprint.

    uv run --offline --no-sync --with torch --with transformers python -m scripts.round4_dev_generate \\
        --model-dir MODEL --tag r4a-control --problems DEV.jsonl \\
        --split-manifest data/synth/round4/design_a_private/split.json --out OUT.jsonl [--resume]
    ... python -m scripts.round4_dev_generate --model-dir MODEL --smoke      # one fixed non-dev prompt
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Iterable

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

GEN_SCHEMA_VERSION = "round4.dev_completions.design_a.v2"
SAMPLER = "explicit-cpu-float32-tokenizer-eos-v2"
SEED_DOMAIN = "r4-design-a-dev"
HASHED_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "vocab.json",
                "merges.txt", "generation_config.json")
SMOKE_SYSTEM = "You are an expert Swift programmer."
SMOKE_USER = "Write a Swift function `func total(_ xs: [Int]) -> Int` that returns the sum of the array."


class GenerationError(RuntimeError):
    """Fail-closed refusal before or during generation."""


# ---------------------------------------------------------------------------------------------- pure helpers

def task_seed(decoding_seed: int, task_id: str, sample_idx: int) -> int:
    digest = hashlib.sha256(f"{SEED_DOMAIN}:{int(decoding_seed)}:{task_id}:{int(sample_idx)}".encode()).digest()
    return int.from_bytes(digest[:8], "big") >> 1  # 63 bits, valid for torch.Generator.manual_seed


def decoding_policy(eval_config: dict) -> dict:
    d = dict(eval_config["decoding"]["private_dev"])
    if d.get("thinking") != "off" or eval_config["prompt_format"]["thinking"] != "off":
        raise GenerationError("Design A private_dev decoding must have thinking off")
    if int(d["samples_per_problem_per_seed"]) < 1 or int(d["max_new_tokens"]) < 1:
        raise GenerationError("invalid sample count or token limit")
    if d["do_sample"] and not (float(d["temperature"]) > 0 and 0 < float(d["top_p"]) <= 1 and int(d["top_k"]) >= 0):
        raise GenerationError("invalid sampling parameters")
    return d


def job_order(problem_ids: Iterable[str], decoding: dict) -> list[tuple[int, str, int]]:
    """(seed, task_id, sample_idx) in a fixed order: seeds as configured, tasks sorted, samples ascending."""
    ids = sorted(problem_ids)
    return [(int(s), tid, k) for s in decoding["seeds"] for tid in ids
            for k in range(int(decoding["samples_per_problem_per_seed"]))]


def pick_token(logits, decoding: dict, generator) -> int:
    """Next token from float32 CPU logits: temperature, then top-k (0 = off), then nucleus top-p, then one draw."""
    import torch
    if not decoding["do_sample"]:
        return int(torch.argmax(logits))
    scores = logits / float(decoding["temperature"])
    k = int(decoding["top_k"])
    if 0 < k < scores.numel():
        kth = torch.topk(scores, k).values[-1]
        scores = scores.masked_fill(scores < kth, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    top_p = float(decoding["top_p"])
    if top_p < 1.0:
        sp, si = torch.sort(probs, descending=True)
        keep = (torch.cumsum(sp, dim=-1) - sp) < top_p  # smallest prefix whose mass reaches top_p
        keep[0] = True
        mask = torch.zeros_like(probs, dtype=torch.bool)
        mask[si[keep]] = True
        probs = torch.where(mask, probs, torch.zeros_like(probs))
        probs = probs / probs.sum()
    return int(torch.multinomial(probs, 1, generator=generator))


def sample_completion(model, prompt_ids: list[int], *, decoding: dict, eos_ids: set[int], seed: int,
                      device) -> tuple[list[int], str]:
    """Token-by-token with the KV cache. Returns (new token ids including a final EOS, 'eos' | 'length')."""
    import torch
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    out: list[int] = []
    cur = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    past = None
    # Transformers >= 5.25 names the KV cache `cache` on input and output; earlier releases use `past_key_values`.
    key = "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"
    with torch.no_grad():
        for _ in range(int(decoding["max_new_tokens"])):
            o = model(input_ids=cur, use_cache=True, **({key: past} if past is not None else {}))
            past = o[key]
            tok = pick_token(o.logits[0, -1].float().cpu(), decoding, gen)
            out.append(tok)
            if tok in eos_ids:
                return out, "eos"
            cur = torch.tensor([[tok]], dtype=torch.long, device=device)
    return out, "length"


def render_prompt_ids(tokenizer, row: dict, thinking: str) -> list[int]:
    from scripts.colab_phase2_sft import render_chat
    msgs = [{"role": "system", "content": row["system"]}, {"role": "user", "content": row["user"]}]
    text = render_chat(tokenizer, msgs, add_generation_prompt=True, thinking=thinking)
    return list(tokenizer(text, add_special_tokens=False)["input_ids"])


def eos_token_ids(tokenizer) -> set[int]:
    """Match the trainer's explicit chat EOS even if a checkpoint adds generation defaults."""
    eos = getattr(tokenizer, "eos_token_id", None)
    if not isinstance(eos, int):
        raise GenerationError("expected one EOS token id on the tokenizer")
    return {eos}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def model_dir_hashes(model_dir: Path) -> dict[str, str]:
    names = sorted({p.name for p in model_dir.glob("*.safetensors")} |
                   {n for n in HASHED_FILES if (model_dir / n).is_file()})
    if not any(n.endswith(".safetensors") for n in names):
        raise GenerationError(f"no *.safetensors in {model_dir}")
    return {n: sha256_file(model_dir / n) for n in names}


def fingerprint(meta: dict) -> str:
    return hashlib.sha256(json.dumps(meta, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def completion_hash(row: dict, run_fingerprint: str) -> str:
    """Bind the generated text and job identity to this exact model and run."""
    return fingerprint({"run": run_fingerprint, "row": {k: v for k, v in row.items() if k != "completion_sha256"}})


def pick_device(name: str):
    import torch
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ---------------------------------------------------------------------------------------------- run

def read_existing(out: Path, plan: list[tuple[int, str, int]], run_fingerprint: str) -> list[dict]:
    """Rows already written, which must be an exact prefix of the plan. A torn final line is truncated away."""
    raw = out.read_bytes()
    keep = raw[: raw.rfind(b"\n") + 1] if not raw.endswith(b"\n") else raw
    rows = [json.loads(line) for line in keep.decode("utf-8").split("\n") if line.strip()]
    if len(rows) > len(plan):
        raise GenerationError("existing output has more rows than the plan")
    for r, (s, tid, k) in zip(rows, plan):
        if (r.get("seed"), r.get("task_id"), r.get("sample_idx")) != (s, tid, k):
            raise GenerationError("existing output is not a prefix of the planned job order")
        if r.get("completion_sha256") != completion_hash(r, run_fingerprint):
            raise GenerationError("existing completion does not match run fingerprint or content")
    if len(keep) != len(raw):
        with open(out, "r+b") as f:
            f.truncate(len(keep))
    return rows


def generate_completions(model, tokenizer, problems: dict[str, dict], *, families: dict[str, str], decoding: dict,
                         out: Path, device, run_fingerprint: str, resume: bool = False, max_seconds: float | None = None,
                         repo: Path = REPO) -> dict[str, Any]:
    """Append one JSON row per planned (seed, task, sample) to `out`. Returns run counters."""
    from eval.round4_design_a_dev import check_private_out
    plan = job_order(problems, decoding)
    eos = eos_token_ids(tokenizer)
    done = read_existing(out, plan, run_fingerprint) if resume else []
    if not resume:
        check_private_out(out, repo)
        out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.close(os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
    prompts: dict[str, list[int]] = {}
    t0 = time.monotonic()
    n_new = n_len = 0
    with open(out, "a", encoding="utf-8") as f:
        for seed, tid, k in plan[len(done):]:
            if max_seconds is not None and time.monotonic() - t0 > max_seconds:
                break
            row = problems[tid]
            if tid not in prompts:
                prompts[tid] = render_prompt_ids(tokenizer, row, decoding["thinking"])
            ids, finish = sample_completion(model, prompts[tid], decoding=decoding, eos_ids=eos,
                                            seed=task_seed(seed, tid, k), device=device)
            rec = {"task_id": tid, "family_id": families[tid], "track": row["track"],
                   "category": row.get("category") or "uncategorized", "seed": seed, "sample_idx": k,
                   "text": tokenizer.decode(ids, skip_special_tokens=True), "gen_tokens": len(ids),
                   "finish": finish}
            rec["completion_sha256"] = completion_hash(rec, run_fingerprint)
            f.write(json.dumps(rec, sort_keys=True, ensure_ascii=False) + "\n")
            f.flush()
            n_new += 1
            n_len += finish == "length"
    total = len(done) + n_new
    return {"planned": len(plan), "written": total, "new": n_new, "hit_token_limit_new": n_len,
            "complete": total == len(plan), "seconds": round(time.monotonic() - t0, 1)}


def load_model(model_dir: Path, dtype_name: str, device):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dtype = {"bf16": torch.bfloat16, "fp32": torch.float32, "fp16": torch.float16}[dtype_name]
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(str(model_dir), dtype=dtype, local_files_only=True,
                                                 trust_remote_code=False)
    return tok, model.to(device).eval()


def main(argv: list[str] | None = None) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--tag")
    ap.add_argument("--problems", type=Path)
    ap.add_argument("--split-manifest", type=Path)
    ap.add_argument("--design-a-config", type=Path, default=REPO / "configs/round4_eval_config_design_a.json")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="bf16", choices=("bf16", "fp32", "fp16"))
    ap.add_argument("--expect-model-sha256", help="refuse unless model.safetensors has this SHA-256")
    ap.add_argument("--max-minutes", type=float, help="stop cleanly after this many minutes (resume later)")
    ap.add_argument("--smoke", action="store_true", help="generate once for a fixed non-dev prompt; write nothing")
    a = ap.parse_args(argv)

    from data_gen import round4_dataset_builder as B
    from eval.round4_design_a_dev import check_private_out, dev_representatives, load_dev_problems, write_private
    from eval.round4_eval_v2 import verify_eval_config_design_a

    model_dir = a.model_dir.expanduser().resolve()
    hashes = model_dir_hashes(model_dir)
    if a.expect_model_sha256 and hashes.get("model.safetensors") != a.expect_model_sha256.lower():
        raise GenerationError("model.safetensors SHA-256 differs from --expect-model-sha256")
    cfg = json.loads(a.design_a_config.read_text(encoding="utf-8"))
    verify_eval_config_design_a(cfg, require_sealed_locked=True)
    decoding = decoding_policy(cfg)

    if a.smoke:
        device = pick_device(a.device)
        tok, model = load_model(model_dir, a.dtype, device)
        row = {"system": SMOKE_SYSTEM, "user": SMOKE_USER}
        ids, finish = sample_completion(model, render_prompt_ids(tok, row, "off"), decoding=decoding,
                                        eos_ids=eos_token_ids(tok), seed=task_seed(0, "smoke", 0),
                                        device=device)
        print(json.dumps({"device": str(device), "model_sha256": hashes, "gen_tokens": len(ids), "finish": finish,
                          "text": tok.decode(ids, skip_special_tokens=True)}, indent=1, ensure_ascii=False))
        return

    if not (a.tag and a.problems and a.split_manifest and a.out):
        ap.error("--tag, --problems, --split-manifest and --out are required unless --smoke")
    manifest = B.load_design_a_manifest(a.split_manifest, a.design_a_config)
    problems = load_dev_problems(a.problems, manifest)
    families = {rid: fid for rid, fid in dev_representatives(manifest).items()}
    out = a.out.expanduser().resolve()
    meta_path = out.with_name(out.name + ".meta.json")

    import torch
    import transformers
    device = pick_device(a.device)
    meta = {"schema_version": GEN_SCHEMA_VERSION, "tag": a.tag, "model_dir": str(model_dir),
            "model_files_sha256": hashes, "dtype": a.dtype, "device": str(device),
            "eval_config_hash": cfg["config_hash"], "split_rules_hash": cfg["provenance"]["split_rules_hash"],
            "manifest_hash": manifest["manifest_hash"],
            "problems_sha256": B.sha256_bytes(a.problems.read_bytes()), "decoding": decoding,
            "seed_domain": SEED_DOMAIN, "sampler": SAMPLER,
            "versions": {"python": platform.python_version(), "torch": torch.__version__,
                         "transformers": transformers.__version__}}
    meta["fingerprint"] = fingerprint(meta)
    if a.resume:
        if not (out.is_file() and meta_path.is_file()):
            raise GenerationError("--resume needs an existing output and its metadata")
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        if old != meta:
            raise GenerationError("--resume refused: model, data, decoding, device or versions changed")
    else:
        check_private_out(out)
        write_private(meta_path, (json.dumps(meta, indent=1, sort_keys=True) + "\n").encode("utf-8"))

    tok, model = load_model(model_dir, a.dtype, device)
    stats = generate_completions(model, tok, problems, families=families, decoding=decoding, out=out,
                                 device=device, run_fingerprint=meta["fingerprint"], resume=a.resume,
                                 max_seconds=None if a.max_minutes is None else a.max_minutes * 60)
    print(json.dumps({"tag": a.tag, "out": str(out), **stats}, indent=1))
    if not stats["complete"]:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
