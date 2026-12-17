"""Offline fixture tests for the Design A private-dev evaluation harness (G1–G3).

Synthetic fixture tasks only (from `tests.test_round4_design_a`), a character tokenizer and a tiny random Qwen2.
No real dev rows, model or tokenizer download, Docker, Swift compilation or network.
    uv run --offline --no-sync --with torch --with transformers python -m unittest tests.test_round4_design_a_dev_eval
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import shutil
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from data_gen import round4_dataset_builder as B
from data_gen import round4_split as S
from eval import round4_design_a_dev as D
from eval import round4_eval_v2 as V2
from tests.test_round4_design_a import DesignAFixture, design_a_config
from tests.test_round4_eval_v2 import FakePool, emitted_marker

try:
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM
    HAS_STACK = True
except ImportError:
    HAS_STACK = False

from scripts import round4_dev_generate as G

REPO = Path(__file__).resolve().parents[1]


class TmpMixin:
    def make_tmp(self) -> Path:
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, True)
        return d

    @staticmethod
    def write_jsonl(path: Path, rows: list[dict]) -> Path:
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return path


# ---------------------------------------------------------------------------------------------- G1

class DevProblemTests(DesignAFixture, TmpMixin):
    def test_selects_exactly_the_bound_representatives(self):
        probs = D.select_dev_problems(self.sft, self.rl, self.manifest)
        reps = {r["id"]: r for r in self.reps["private_dev"]}
        self.assertEqual([p["id"] for p in probs], sorted(reps))
        self.assertEqual({p["track"] for p in probs}, {"algo_unit", "context_unit"})
        self.assertEqual(sum(p["track"] == "algo_unit" for p in probs), 25)
        rl_by_id = {r["id"]: r for r in self.rl}
        for p in probs:
            self.assertEqual(p, rl_by_id[p["id"]], "rows must be returned unchanged")
            self.assertEqual(S.design_a_row_sha256(p),
                             self.fams[reps[p["id"]]["family_id"]]["representative_sha256"]["rl"])
        sealed = B.sealed_identifiers(self.manifest)
        blob = B.jsonl_bytes(probs).decode()
        self.assertFalse(any(json.dumps(x) in blob for x in sealed))
        self.assertFalse({p["id"] for p in probs} & self.split_ids("sealed_test"))

    def test_changed_or_missing_rows_refused(self):
        rep = min(r["id"] for r in self.reps["private_dev"])
        rl = copy.deepcopy(self.rl)
        next(r for r in rl if r["id"] == rep)["tests"] += "\n"
        with self.assertRaisesRegex(D.DevProblemError, "routing refused"):
            D.select_dev_problems(self.sft, rl, self.manifest)
        with self.assertRaisesRegex(D.DevProblemError, "routing refused"):
            D.select_dev_problems(self.sft, [r for r in self.rl if r["id"] != rep], self.manifest)

    def test_manifest_hash_or_track_mismatch_refused(self):
        rep = self.reps["private_dev"][0]
        other = "algo_unit" if rep["rl"]["track"] == "context_unit" else "context_unit"
        # Keep the SFT binding valid so only the RL-view check can fire.
        for field, value, msg in (("representative_sha256",
                                   {"sft": S.design_a_row_sha256(rep["sft"]), "rl": "0" * 64},
                                   "differs from its manifest-bound RL row"),
                                  ("track", other, "track")):
            with self.subTest(field):
                m = copy.deepcopy(self.manifest)
                m["families"][rep["family_id"]][field] = value
                with self.assertRaisesRegex(D.DevProblemError, msg):
                    D.select_dev_problems(self.sft, self.rl, m)

    def test_sealed_guard_is_last_line(self):
        rep = min(r["id"] for r in self.reps["private_dev"])
        real = B.sealed_identifiers
        with mock.patch.object(B, "sealed_identifiers", lambda m: real(m) | {rep}), \
                self.assertRaisesRegex(D.DevProblemError, "sealed_test"):
            D.select_dev_problems(self.sft, self.rl, self.manifest)

    def test_file_round_trip_and_tamper(self):
        tmp = self.make_tmp()
        probs = D.select_dev_problems(self.sft, self.rl, self.manifest)
        p = D.write_private(tmp / "dev" / "dev.jsonl", B.jsonl_bytes(probs))
        self.assertEqual(stat.S_IMODE(p.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(p.parent.stat().st_mode), 0o700)
        self.assertEqual(set(D.load_dev_problems(p, self.manifest)), {r["id"] for r in probs})
        for name, rows in (("missing", probs[1:]), ("extra", probs + [self.reps["sealed_test"][0]["rl"]]),
                           ("dup", probs + probs[:1]),
                           ("tamper", [probs[0] | {"tests": probs[0]["tests"] + " "}] + probs[1:])):
            with self.subTest(name), self.assertRaises(D.DevProblemError):
                D.load_dev_problems(self.write_jsonl(tmp / f"{name}.jsonl", rows), self.manifest)

    def test_extract_cli(self):
        tmp = self.make_tmp()
        sft = self.write_jsonl(tmp / "sft.jsonl", self.sft)
        rl = self.write_jsonl(tmp / "rl.jsonl", self.rl)
        man = tmp / "split.json"
        man.write_text(json.dumps(self.manifest))
        out = tmp / "p" / "dev.jsonl"
        argv = ["x", "--sft", str(sft), "--rl", str(rl), "--split-manifest", str(man), "--out", str(out)]
        buf = io.StringIO()
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(buf):
            D.main()
        shown = json.loads(buf.getvalue())
        self.assertEqual((shown["problems"], shown["tracks"]), (50, {"algo_unit": 25, "context_unit": 25}))
        self.assertNotIn(self.reps["private_dev"][0]["id"], buf.getvalue(), "terminal output stays aggregate")
        with mock.patch.object(sys, "argv", argv), self.assertRaisesRegex(D.DevProblemError, "overwrite"):
            D.main()


class PrivateOutTests(TmpMixin, unittest.TestCase):
    def test_paths(self):
        tmp = self.make_tmp()
        self.assertEqual(D.check_private_out(tmp / "a.json"), (tmp / "a.json").resolve())
        self.assertTrue(str(D.check_private_out(REPO / "data/synth/round4/_never_written_probe.jsonl"))
                        .endswith("_never_written_probe.jsonl"))
        for bad in ("results/_probe.json", "docs/_probe.json", "configs/_probe.json", "data/eval/_probe.json",
                    "checkpoints/_probe.json"):
            with self.subTest(bad), self.assertRaises(D.DevProblemError):
                D.check_private_out(REPO / bad)
        (tmp / "exists").write_text("x")
        with self.assertRaisesRegex(D.DevProblemError, "overwrite"):
            D.write_private(tmp / "exists", b"y")
        self.assertEqual((tmp / "exists").read_text(), "x")


# ---------------------------------------------------------------------------------------------- G3

def outcome(tid, fam, track, seed, *, compiled, passed):
    return {"task_id": tid, "family_id": fam, "track": track, "category": "c", "seed": seed, "sample_idx": 0,
            "gen_tokens": 5, "compiled": compiled, "passed": passed,
            "status": "pass" if passed else ("test_fail" if compiled else "compile_error"),
            "error_bucket": "pass" if passed else ("test_fail" if compiled else "other")}


class ArmRuleTests(DesignAFixture):
    def setUp(self):
        self.cfg = design_a_config()
        self.tasks = sorted((r["id"], r["family_id"], r["rl"]["track"]) for r in self.reps["private_dev"])

    def report(self, tag, fate):
        """fate(task_id, track, seed) -> (compiled, passed)."""
        outs = []
        for tid, fam, track in self.tasks:
            for seed in (101, 202):
                c, p = fate(tid, track, seed)
                outs.append(outcome(tid, fam, track, seed, compiled=c, passed=p))
        return V2.summarize_task_outcomes_v2(outs, eval_config=self.cfg, tag=tag)

    def ctx(self, n):
        return [t for t, _, tr in self.tasks if tr == "context_unit"][:n]

    def test_clear_treatment_gain(self):
        base = lambda t, tr, s: (tr == "algo_unit" or t not in self.ctx(6), tr == "algo_unit")
        better = lambda t, tr, s: (True, tr == "algo_unit" or t in self.ctx(4))
        r = V2.compare_design_a_arms(self.report("T", better), self.report("C", base), eval_config=self.cfg)
        self.assertEqual(r["arm_decision"], "prefer_treatment")
        self.assertTrue(r["gain_survives_any_one_family_dropped"])
        self.assertFalse(r["is_promotion_decision"])
        self.assertEqual(r["per_seed"]["101"]["dev_pass_at_1_delta_pp"], 8.0)

    def test_single_family_gain_retains_control(self):
        one = self.ctx(1)[0]
        base = lambda t, tr, s: (t != one, False)
        better = lambda t, tr, s: (True, t == one)
        r = V2.compare_design_a_arms(self.report("T", better), self.report("C", base), eval_config=self.cfg)
        self.assertTrue(all(v["seed_rule_passed"] for v in r["per_seed"].values()))
        self.assertFalse(r["gain_survives_any_one_family_dropped"])
        self.assertEqual(r["arm_decision"], "retain_control")

    def test_one_seed_failing_retains_control(self):
        base = lambda t, tr, s: (True, False)
        better = lambda t, tr, s: (True, s == 101 and t in self.ctx(5))
        r = V2.compare_design_a_arms(self.report("T", better), self.report("C", base), eval_config=self.cfg)
        self.assertFalse(r["per_seed"]["202"]["seed_rule_passed"])
        self.assertEqual(r["arm_decision"], "retain_control")

    def test_zero_algo_loss_is_stricter_than_promotion(self):
        fake = {"eval_config_hash": "h", "marker_policy_hash": "m", "overall_pass_at_1_bootstrap": {},
                "leave_one_family_out": {"min_lofo_delta_pp": 3.0},
                "per_seed_gates": {s: {"dev_pass_at_1_delta_pp": 4.0, "context_compile_delta_pp": 4.0,
                                       "algo_pass_at_1_delta_pp": -1.0, "seed_gate_passed": True}
                                   for s in ("101", "202")}}
        rep = {"tag": "x"}
        with mock.patch.object(V2, "compare_private_dev_reports_v2", return_value=fake):
            r = V2.compare_design_a_arms(rep, rep, eval_config=self.cfg)
        self.assertEqual(r["arm_decision"], "retain_control")

    def test_non_design_a_and_mismatched_refused(self):
        rep = self.report("C", lambda t, tr, s: (True, True))
        v2_cfg = json.loads((REPO / V2.V2_CONFIG_PATH).read_text())
        with self.assertRaises(V2.ReportBindingError):
            V2.compare_design_a_arms(rep, rep, eval_config=v2_cfg)
        bad = copy.deepcopy(rep)
        bad["split_rules_hash"] = "0" * 64
        with self.assertRaises(V2.ReportBindingError):
            V2.compare_design_a_arms(bad, rep, eval_config=self.cfg)

    def test_coverage(self):
        ids = {t for t, _, _ in self.tasks}
        full = [{"task_id": t, "seed": s, "sample_idx": 0} for t in ids for s in (101, 202)]
        V2.check_completion_coverage(full, ids, self.cfg)
        for name, rows in (("missing", full[1:]), ("dup", full + full[:1]),
                           ("seed", full + [{"task_id": min(ids), "seed": 7, "sample_idx": 0}]),
                           ("sample", full + [{"task_id": min(ids), "seed": 101, "sample_idx": 1}]),
                           ("unknown", full[1:] + [{"task_id": "zzz", "seed": 101, "sample_idx": 0}]),
                           ("malformed", full[1:] + [{"task_id": "x"}])):
            with self.subTest(name), self.assertRaises(V2.ReportBindingError):
                V2.check_completion_coverage(rows, ids, self.cfg)


class ScoreDevCliTests(DesignAFixture, TmpMixin):
    def setUp(self):
        self.cfg = design_a_config()
        self.tmp = self.make_tmp()
        probs = D.select_dev_problems(self.sft, self.rl, self.manifest)
        self.problems = D.write_private(self.tmp / "dev.jsonl", B.jsonl_bytes(probs))
        self.man = self.tmp / "split.json"
        self.man.write_text(json.dumps(self.manifest))
        fams = D.dev_representatives(self.manifest)
        self.rows = [{"task_id": p["id"], "family_id": fams[p["id"]], "track": p["track"], "category": p["category"],
                      "seed": s, "sample_idx": 0, "text": "```swift\nlet ok = 1\n```", "gen_tokens": 4,
                      "finish": "eos"} for s in (101, 202) for p in probs]
        self.meta = {"tag": "r4a-control", "eval_config_hash": self.cfg["config_hash"],
                     "split_rules_hash": self.cfg["provenance"]["split_rules_hash"],
                     "manifest_hash": self.manifest["manifest_hash"],
                     "problems_sha256": B.sha256_bytes(self.problems.read_bytes()),
                     "decoding": self.cfg["decoding"]["private_dev"], "schema_version": G.GEN_SCHEMA_VERSION,
                     "seed_domain": G.SEED_DOMAIN, "sampler": G.SAMPLER,
                     "model_files_sha256": {"model.safetensors": "ab" * 32}, "device": "cpu", "dtype": "bf16",
                     "versions": {}}

        self.meta["fingerprint"] = G.fingerprint(self.meta)
        for row in self.rows:
            row["completion_sha256"] = G.completion_hash(row, self.meta["fingerprint"])

    def run_cli(self, argv, *, rows=None, meta=None, docker_rc=0, name="c"):
        comp = self.write_jsonl(self.tmp / f"{name}.jsonl", self.rows if rows is None else rows)
        if meta is not False:
            (self.tmp / f"{name}.jsonl.meta.json").write_text(json.dumps(self.meta if meta is None else meta))
        pool = FakePool()

        @contextlib.contextmanager
        def fake_compile_pool(workers, image, compile_timeout_s):
            self.assertEqual(image, self.cfg["compiler"]["docker_image"])
            yield pool

        def fake_run(job_dir, image=None, run_timeout_s=None):
            return SimpleNamespace(status="ok", stdout="\n" + emitted_marker(pool.sources[-1]) + "\n", stderr="")

        real_run = __import__("subprocess").run

        def fake_subprocess_run(cmd, *a, **kw):
            if cmd[:3] == ["docker", "image", "inspect"]:
                return SimpleNamespace(returncode=docker_rc)
            return real_run(cmd, *a, **kw)

        full = ["x", "score-dev", "--completions", str(comp), "--problems", str(self.problems),
                "--split-manifest", str(self.man)] + argv
        buf = io.StringIO()
        with mock.patch.object(sys, "argv", full), mock.patch.object(V2, "CompilePool", fake_compile_pool), \
                mock.patch.object(V2, "run_binary", fake_run), mock.patch.object(V2, "cleanup_job", lambda d: None), \
                mock.patch("subprocess.run", fake_subprocess_run), contextlib.redirect_stdout(buf):
            V2.main()
        return buf.getvalue(), pool

    def test_scores_binds_and_stays_private(self):
        out = self.tmp / "rep" / "control.json"
        shown, pool = self.run_cli(["--tag", "r4a-control", "--out", str(out)])
        self.assertEqual(len(pool.sources), 100)
        rep = json.loads(out.read_text())
        self.assertEqual(stat.S_IMODE(out.stat().st_mode), 0o600)
        self.assertEqual(rep["split_rules_hash"], self.cfg["provenance"]["split_rules_hash"])
        self.assertEqual(rep["model_id"], "r4a-control@" + "ab" * 32)
        self.assertEqual(rep["overall"]["pass_at_1"], 1.0)
        V2.verify_report_binding(rep, self.cfg)
        for tid in D.dev_representatives(self.manifest):
            self.assertNotIn(tid, shown, "terminal output must not name dev tasks")

        # compare-arms on two reports, printed without family identifiers
        argv = ["x", "compare-arms", "--treatment", str(out), "--control", str(out)]
        buf = io.StringIO()
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(buf):
            V2.main()
        res = json.loads(buf.getvalue())
        self.assertEqual(res["arm_decision"], "retain_control")
        self.assertNotIn("most_influential_family_id", res["leave_one_family_out"])
        argv = ["x", "promote", "--candidate", str(out), "--baseline", str(out)]
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
            V2.main()
        other = self.tmp / "other.json"
        argv[-1] = str(other)
        rep["generation"]["dtype"] = "fp32"
        other.write_text(json.dumps(rep))
        with mock.patch.object(sys, "argv", argv), self.assertRaisesRegex(V2.ReportBindingError, "dtype"):
            V2.main()

    def test_swapped_weights_and_edited_completions_refused(self):
        args = ["--tag", "r4a-control", "--out", str(self.tmp / "r.json")]
        other = self.meta | {"model_files_sha256": {"model.safetensors": "cd" * 32}}
        with self.assertRaisesRegex(V2.ReportBindingError, "invalid generation fingerprint"):
            self.run_cli(args, meta=other)
        other.pop("fingerprint")
        other["fingerprint"] = G.fingerprint(other)
        with self.assertRaisesRegex(V2.ReportBindingError, "completion content"):
            self.run_cli(args, meta=other, name="swapped")
        with self.assertRaisesRegex(V2.ReportBindingError, "completion content"):
            self.run_cli(args, rows=[self.rows[0] | {"text": ""}] + self.rows[1:], name="edited")

    def test_refusals(self):
        out = str(self.tmp / "r.json")
        cases = [
            ("incomplete", dict(rows=self.rows[1:]), V2.ReportBindingError),
            ("no meta", dict(meta=False), V2.ReportBindingError),
            ("meta config", dict(meta=self.meta | {"eval_config_hash": "0" * 64}), V2.ReportBindingError),
            ("meta problems", dict(meta=self.meta | {"problems_sha256": "0" * 64}), V2.ReportBindingError),
            ("meta decoding", dict(meta=self.meta | {"decoding": {}}), V2.ReportBindingError),
            ("meta tag", dict(meta=self.meta | {"tag": "other"}), V2.ReportBindingError),
            ("no image", dict(docker_rc=1), SystemExit),
            ("sealed", dict(rows=self.rows[1:] + [self.rows[0] | {"task_id": self.reps["sealed_test"][0]["id"]}]),
             V2.ReportBindingError),
        ]
        for i, (name, kw, exc) in enumerate(cases):
            with self.subTest(name), self.assertRaises(exc):
                self.run_cli(["--tag", "r4a-control", "--out", out], name=f"c{i}", **kw)
            self.assertFalse(Path(out).exists(), "a refused scoring run writes no report")


# ---------------------------------------------------------------------------------------------- G2

class CharTokenizer:
    pad_token = eos_token = "\x00"
    pad_token_id = eos_token_id = 0

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, enable_thinking=False):
        text = "".join(f"<{m['role']}>{m['content'][:60]}\n" for m in messages)
        return text + ("<assistant>" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [min(ord(c), 127) for c in text]}

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids if not (skip_special_tokens and i == 0))


def tiny_model(seed=7):
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=128, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                      num_attention_heads=2, num_key_value_heads=1, tie_word_embeddings=True,
                      max_position_embeddings=1024)
    return Qwen2ForCausalLM(cfg).eval()


@unittest.skipUnless(HAS_STACK, "torch/transformers not installed")
class SamplerTests(unittest.TestCase):
    def test_only_chat_eos(self):
        self.assertEqual(G.eos_token_ids(SimpleNamespace(eos_token_id=151645)), {151645})
        with self.assertRaises(G.GenerationError):
            G.eos_token_ids(SimpleNamespace(eos_token_id=None))

    DEC = {"do_sample": True, "temperature": 0.2, "top_p": 0.95, "top_k": 0, "max_new_tokens": 12,
           "thinking": "off", "seeds": [101, 202], "samples_per_problem_per_seed": 1}

    def test_task_seed_and_order(self):
        a = G.task_seed(101, "t1", 0)
        self.assertEqual(a, G.task_seed(101, "t1", 0))
        self.assertEqual(len({a, G.task_seed(202, "t1", 0), G.task_seed(101, "t2", 0), G.task_seed(101, "t1", 1)}), 4)
        self.assertLess(a, 2 ** 63)
        self.assertEqual(G.job_order(["b", "a"], self.DEC), [(101, "a", 0), (101, "b", 0), (202, "a", 0),
                                                             (202, "b", 0)])

    def test_policy_from_frozen_config(self):
        cfg = design_a_config()
        d = G.decoding_policy(cfg)
        self.assertEqual((d["temperature"], d["top_p"], d["top_k"], d["max_new_tokens"]), (0.2, 0.95, 0, 1024))
        bad = copy.deepcopy(cfg)
        bad["decoding"]["private_dev"]["thinking"] = "on"
        with self.assertRaises(G.GenerationError):
            G.decoding_policy(bad)

    def test_pick_token_filters(self):
        logits = torch.log(torch.tensor([0.5, 0.3, 0.15, 0.05]))
        g = torch.Generator().manual_seed(0)
        greedy = self.DEC | {"do_sample": False}
        self.assertEqual(G.pick_token(logits, greedy, g), 0)
        nucleus = self.DEC | {"temperature": 1.0, "top_p": 0.6}
        self.assertEqual({G.pick_token(logits, nucleus, g) for _ in range(300)}, {0, 1})
        topk = self.DEC | {"temperature": 1.0, "top_p": 1.0, "top_k": 1}
        self.assertEqual({G.pick_token(logits, topk, g) for _ in range(50)}, {0})
        full = self.DEC | {"temperature": 1.0, "top_p": 1.0}
        self.assertEqual({G.pick_token(logits, full, g) for _ in range(2000)}, {0, 1, 2, 3})
        draws = lambda: [G.pick_token(logits, full, torch.Generator().manual_seed(5)) for _ in range(3)]
        self.assertEqual(draws(), draws())

    def test_kv_cache_matches_full_recompute_and_ignores_model_defaults(self):
        model, prompt = tiny_model(), [60, 61, 62, 10, 40]
        dec = self.DEC | {"temperature": 1.0}
        ids, finish = G.sample_completion(model, prompt, decoding=dec, eos_ids={0}, seed=11, device="cpu")
        gen = torch.Generator().manual_seed(11)
        ref, cur = [], list(prompt)
        with torch.no_grad():
            for _ in range(dec["max_new_tokens"]):
                tok = G.pick_token(model(torch.tensor([cur])).logits[0, -1].float(), dec, gen)
                ref.append(tok)
                cur.append(tok)
                if tok == 0:
                    break
        self.assertEqual(ids, ref)
        self.assertEqual(finish, "eos" if ref[-1] == 0 else "length")
        model.generation_config.top_k, model.generation_config.repetition_penalty = 1, 5.0
        self.assertEqual(G.sample_completion(model, prompt, decoding=dec, eos_ids={0}, seed=11, device="cpu")[0], ids)


@unittest.skipUnless(HAS_STACK, "torch/transformers not installed")
class GenerateRunTests(DesignAFixture, TmpMixin):
    def setUp(self):
        self.tmp = self.make_tmp()
        self.cfg = design_a_config()
        self.dec = G.decoding_policy(self.cfg) | {"max_new_tokens": 6}
        probs = D.select_dev_problems(self.sft, self.rl, self.manifest)
        self.problems = {p["id"]: p for p in probs}
        self.families = D.dev_representatives(self.manifest)

    def gen(self, out, model=None, **kw):
        return G.generate_completions(model or tiny_model(), CharTokenizer(), self.problems, families=self.families,
                                      decoding=self.dec, out=out, device="cpu", run_fingerprint="fixture", **kw)

    def test_full_run_rows_and_paired_seeds(self):
        out = self.tmp / "g" / "a.jsonl"
        stats = self.gen(out)
        self.assertTrue(stats["complete"])
        self.assertEqual(stat.S_IMODE(out.stat().st_mode), 0o600)
        rows = [json.loads(x) for x in out.read_text().splitlines()]
        self.assertEqual([(r["seed"], r["task_id"], r["sample_idx"]) for r in rows],
                         G.job_order(self.problems, self.dec))
        self.assertTrue(all(r["family_id"] == self.families[r["task_id"]] for r in rows))
        self.assertTrue(all(1 <= r["gen_tokens"] <= 6 and r["finish"] in ("eos", "length") for r in rows))
        V2.check_completion_coverage(rows, set(self.problems), self.cfg)
        again = self.tmp / "g" / "b.jsonl"
        self.gen(again)
        self.assertEqual(out.read_bytes(), again.read_bytes(), "same model and seeds must reproduce exactly")
        with self.assertRaises(D.DevProblemError):
            self.gen(out)

    def test_resume_after_torn_write(self):
        full, part = self.tmp / "full.jsonl", self.tmp / "part.jsonl"
        self.gen(full)
        lines = full.read_bytes().splitlines(keepends=True)
        part.write_bytes(b"".join(lines[:37]) + lines[37][:20])
        stats = self.gen(part, resume=True)
        self.assertEqual((stats["new"], stats["complete"]), (len(lines) - 37, True))
        self.assertEqual(part.read_bytes(), full.read_bytes())
        with self.assertRaisesRegex(G.GenerationError, "fingerprint"):
            G.read_existing(part, G.job_order(self.problems, self.dec), "different-run")
        shuffled = self.tmp / "bad.jsonl"
        shuffled.write_bytes(lines[1] + lines[0])
        with self.assertRaisesRegex(G.GenerationError, "prefix"):
            self.gen(shuffled, resume=True)

    def test_main_binds_metadata_and_resume_fingerprint(self):
        model_dir = self.tmp / "model"
        model_dir.mkdir()
        (model_dir / "model.safetensors").write_bytes(b"fixture-weights")
        (model_dir / "config.json").write_text("{}")
        man = self.tmp / "split.json"
        man.write_text(json.dumps(self.manifest))
        probs = D.write_private(self.tmp / "dev.jsonl", B.jsonl_bytes(list(self.problems.values())))
        out = self.tmp / "o" / "control.jsonl"
        base = ["--model-dir", str(model_dir), "--tag", "r4a-control", "--problems", str(probs),
                "--split-manifest", str(man), "--out", str(out), "--device", "cpu"]
        loads = []

        def fake_load(d, dtype, device):
            loads.append(dtype)
            return CharTokenizer(), tiny_model()
        real_policy = G.decoding_policy
        small = lambda cfg: real_policy(cfg) | {"max_new_tokens": 3}
        with mock.patch.object(G, "load_model", fake_load), mock.patch.object(G, "decoding_policy", small), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(G.GenerationError, "expect-model-sha256"):
                G.main(base + ["--expect-model-sha256", "0" * 64])
            with self.assertRaises(SystemExit) as cm:
                G.main(base + ["--max-minutes", "0"])
            self.assertEqual(cm.exception.code, 3)
            meta = json.loads(out.with_name(out.name + ".meta.json").read_text())
            self.assertEqual(meta["model_files_sha256"]["model.safetensors"],
                             G.sha256_file(model_dir / "model.safetensors"))
            self.assertEqual(meta["decoding"]["max_new_tokens"], 3)
            with self.assertRaisesRegex(G.GenerationError, "resume refused"):
                G.main(base + ["--resume", "--dtype", "fp32"])
            G.main(base + ["--resume"])
            with self.assertRaises(D.DevProblemError):
                G.main(base)
        rows = [json.loads(x) for x in out.read_text().splitlines()]
        self.assertEqual(len(rows), 100)
        # Replacing the test decoding policy with the frozen policy must invalidate the fingerprint.
        meta["decoding"] = self.cfg["decoding"]["private_dev"]
        with self.assertRaisesRegex(V2.ReportBindingError, "invalid generation fingerprint"):
            V2._check_generation_meta(meta, self.cfg, self.manifest, probs)


if __name__ == "__main__":
    unittest.main()
