"""Round 5 retraining recipe: dataset merge, screens, run commands, stop rules, bundle and the fixed pass mark."""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
RECIPE = REPO / "configs/round5_recipe.json"


def r3_pair(i: int, track: str = "algo_unit") -> tuple[dict, dict]:
    rid = f"r3_x_{i:04d}"
    base = {"id": rid, "source": f"r3_deepseek_{track}", "category": "c", "system": "s", "user": f"task {i}"}
    sft = {**base, "difficulty": "medium", "teacher": "deepseek-flash", "assistant": "```swift\nlet a = 1\n```",
           "verified": "compile_and_test"}
    rl = {**base, "track": track, "kind": "unit_assert", "context": "struct A {}" if track == "context_unit" else "",
          "tests": "assert(true)", "pass_marker": "__SWIFT_UNIT_PASS__"}
    return sft, rl


def r4_pair(i: int, source: str = "exercism_swift") -> tuple[dict, dict]:
    sft, rl = r3_pair(i)
    for r in (sft, rl):
        r.update(id=f"r4_{i:04d}", family_id=f"fam_{i}", train_only=True, source=source, track="algo_unit")
    return sft, rl


class DatasetTests(unittest.TestCase):
    def setUp(self):
        from data_gen import round5_dataset as D
        self.D = D

    def test_older_rows_gain_the_fields_the_strict_trainer_needs(self):
        s, r = r3_pair(1, "context_unit")
        sft, rl = self.D.normalize_r3([s], [r])
        self.assertEqual(sft[0]["track"], "context_unit")
        self.assertEqual(sft[0]["context"], "struct A {}")
        self.assertEqual(sft[0]["family_id"], rl[0]["family_id"])
        self.assertIs(sft[0]["train_only"], True)
        self.assertEqual(sft[0]["assistant"], s["assistant"])

    def test_views_with_different_prompts_or_ids_are_refused(self):
        s, r = r3_pair(1)
        with self.assertRaises(self.D.Round5Error):
            self.D.normalize_r3([s], [{**r, "user": "other"}])
        with self.assertRaises(self.D.Round5Error):
            self.D.normalize_r3([s], [])

    def test_a_flag_on_either_view_removes_the_whole_pair(self):
        pairs = [r3_pair(i) for i in range(3)]
        sft, rl = self.D.normalize_r3([p[0] for p in pairs], [p[1] for p in pairs])
        flagged = self.D.flagged_ids(["rl r3_x_0001: held-out dedup why", "sft r3_x_0002: detector v2 restriction x []"])
        kept_s, kept_r = self.D.drop_ids(sft, rl, flagged)
        self.assertEqual([r["id"] for r in kept_s], ["r3_x_0000"])
        self.assertEqual([r["id"] for r in kept_r], ["r3_x_0000"])

    def test_an_unreadable_screen_message_is_never_ignored(self):
        with self.assertRaises(self.D.Round5Error):
            self.D.flagged_ids(["something unexpected"])

    def test_only_deepseek_and_exercism_rows_are_allowed(self):
        ok = [r4_pair(1)[0], {**r4_pair(2)[0], "source": "r4_deepseek_algo", "teacher": "deepseek-flash"}]
        self.D.check_provenance(ok)
        for bad in ({"source": "magicoder_oss_swift"}, {"source": "r4_deepseek_algo", "teacher": "gpt-4"},
                    {"source": "deepseek_context_synth_v2", "teacher": None, "model": None}):
            with self.assertRaises(self.D.Round5Error):
                self.D.check_provenance([{**r4_pair(3)[0], **bad}])

    def test_rows_with_unstable_or_unchecked_tests_never_reach_training(self):
        pairs = [r4_pair(i) for i in range(3)]
        sft, rl = [p[0] for p in pairs], [p[1] for p in pairs]
        record = {r["id"]: {"sha256": self.D.stability_key(s, r), "failures": 0} for s, r in zip(sft, rl)}
        record["r4_0001"]["failures"] = 1
        kept_s, kept_r, dropped = self.D.keep_stable(sft, rl, record)
        self.assertEqual(([r["id"] for r in kept_s], [r["id"] for r in kept_r], dropped),
                         (["r4_0000", "r4_0002"], ["r4_0000", "r4_0002"], 1))
        with self.assertRaises(self.D.Round5Error):  # the row changed after it was checked
            self.D.keep_stable(sft, [{**rl[0], "tests": "assert(false)"}, *rl[1:]], record)
        del record["r4_0002"]
        with self.assertRaises(self.D.Round5Error):
            self.D.keep_stable(sft, rl, record)

    def test_changed_input_file_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.jsonl"
            p.write_text('{"id": 1}\n')
            good = hashlib.sha256(p.read_bytes()).hexdigest()
            self.assertEqual(self.D.read_pinned(p, good), [{"id": 1}])
            with self.assertRaises(self.D.Round5Error):
                self.D.read_pinned(p, "0" * 64)


@unittest.skipUnless(importlib.util.find_spec("torch"), "torch not installed")
class BundleTests(unittest.TestCase):
    def test_bundle_carries_code_and_data_but_no_benchmark_or_private_test_files(self):
        from data_gen import round5_dataset as D
        with tempfile.TemporaryDirectory() as d:
            data = Path(d) / "dataset"
            data.mkdir()
            for n in ("sft_train.jsonl", "sft_val.jsonl", "rl_problems.jsonl"):
                (data / n).write_text("{}\n")
            out = Path(d) / "b.zip"
            D.write_bundle(data, out)
            names = zipfile.ZipFile(out).namelist()
            self.assertIn("scripts/round5_run.py", names)
            self.assertIn("round5_data/rl_problems.jsonl", names)
            self.assertIn("configs/round5_rl2_recipe.json", names)
            self.assertFalse([n for n in names if n.startswith("data/") or "cal_tier_private" in n
                              or n.endswith(("humaneval_swift.jsonl", "problems.jsonl")) and "round5_data" not in n])
            # The unpacked bundle must be importable on its own, without the benchmark files.
            root = Path(d) / "u"
            zipfile.ZipFile(out).extractall(root)
            p = subprocess.run([sys.executable, "-c", "import scripts.round5_run, scripts.colab_phase2_sft, "
                                "scripts.colab_phase3_grpo"], cwd=root, capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stderr[-600:])


class NotebookTests(unittest.TestCase):
    def test_notebook_pins_the_bundle_and_every_code_cell_parses(self):
        import ast
        from data_gen import round5_dataset as D
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "n.ipynb"
            D.write_notebook("ab" * 32, out)
            cells = ["".join(c["source"]) for c in json.loads(out.read_text())["cells"] if c["cell_type"] == "code"]
            for c in cells:
                ast.parse(c)
            joined = "\n".join(cells)
            for need in ("ab" * 32, "scripts/round5_run.py", "'--cap-minutes', str(CAP_MINUTES)", "swiftly install --use 6.4.3", "flush_and_unmount"):
                self.assertIn(need, joined)


class RunTests(unittest.TestCase):
    def setUp(self):
        from scripts import round5_run as R
        self.R = R
        self.recipe = json.loads(RECIPE.read_text())

    def test_both_stages_use_the_fixed_precision_and_skip_public_benchmarks(self):
        for cmd in (self.R.sft_command(self.recipe, Path("/d"), Path("/b")),
                    self.R.grpo_command(self.recipe, Path("/d"), Path("/b"))):
            self.assertEqual(cmd[cmd.index("--precision") + 1], "fp32_master_bf16")
            self.assertIn("--skip-public-eval", cmd)
            self.assertEqual(cmd[cmd.index("--backup-dir") + 1], "/b")

    def test_rl_starts_from_the_final_sft_checkpoint(self):
        sft = self.R.sft_command(self.recipe, Path("/d"), Path("/b"))
        grpo = self.R.grpo_command(self.recipe, Path("/d"), Path("/b"))
        self.assertEqual(grpo[grpo.index("--sft-ckpt") + 1], sft[sft.index("--ckpt-dir") + 1] + "/final")

    def test_trainers_accept_every_flag_in_the_commands(self):
        import re
        for cmd in (self.R.sft_command(self.recipe, Path("/d"), Path("/b")),
                    self.R.grpo_command(self.recipe, Path("/d"), Path("/b"))):
            script = next(c for c in cmd if c.endswith(".py"))
            known = set(re.findall(r'add_argument\("(--[\w-]+)"', (REPO / script).read_text()))
            self.assertFalse({c for c in cmd if c.startswith("--")} - known)

    def _line(self, step, compile_=70.0, kl="0.0200", loss="0.0100", minutes=None):
        m = step * 0.5 if minutes is None else minutes
        return (f"  [step {step:03d}/300] rew=0.300 compile={compile_:.1f}% pass=20.0% (ctx=10.0% algo=25.0%) "
                f"active=3/5 kl={kl} step_kl=0.0010 epochs=2 loss={loss} ({m:.1f}m)")

    def _feed(self, lines, cap=360.0):
        mon = self.R.GrpoMonitor(self.recipe["stop_rules"], cap_minutes=cap)
        for l in lines:
            why = mon.feed(l)
            if why:
                return why
        return None

    def test_healthy_run_is_not_stopped(self):
        self.assertIsNone(self._feed([self._line(s) for s in range(5, 301, 5)] + ["unrelated output"]))

    def test_nan_or_repeated_high_kl_stops_but_one_spike_does_not(self):
        self.assertIn("nan", self._feed([self._line(5, loss="nan")]))
        self.assertIsNone(self._feed([self._line(5), self._line(10, kl="2.5000"), self._line(15)]))
        self.assertIn("kl", self._feed([self._line(5, kl="2.5000"), self._line(10, kl="2.5000")]))

    def test_compile_collapse_stops(self):
        lines = [self._line(s) for s in range(5, 55, 5)] + [self._line(s, compile_=20.0) for s in range(55, 85, 5)]
        self.assertIn("compile", self._feed(lines))

    def test_run_projected_past_the_time_cap_stops_early(self):
        self.assertIn("time", self._feed([self._line(s, minutes=s * 2.0) for s in (5, 10, 15, 20)], cap=360.0))

    def test_failed_or_stopped_stage_raises(self):
        with self.assertRaises(SystemExit):
            self.R.stream([sys.executable, "-c", "raise SystemExit(3)"], cwd=REPO, cap_minutes=1)
        mon = self.R.GrpoMonitor(self.recipe["stop_rules"], cap_minutes=360)
        code = f"import time; print({self._line(5, loss='nan')!r}, flush=True); time.sleep(60)"
        with self.assertRaises(SystemExit) as e:
            self.R.stream([sys.executable, "-c", code], cwd=REPO, cap_minutes=1, monitor=mon)
        self.assertIn("nan", str(e.exception))

    def test_silent_process_is_stopped_at_the_time_cap(self):
        with self.assertRaises(SystemExit) as e:
            self.R.stream([sys.executable, "-c", "import time; time.sleep(60)"], cwd=REPO, cap_minutes=0.02)
        self.assertIn("time cap", str(e.exception))

    def test_time_cap_can_be_lowered_for_a_dearer_gpu_but_never_raised(self):
        self.assertEqual(self.R.cap_minutes(self.recipe, None), 360)
        self.assertEqual(self.R.cap_minutes(self.recipe, 130), 130)
        for bad in (361, 0, float("nan")):
            with self.assertRaises(SystemExit):
                self.R.cap_minutes(self.recipe, bad)

    def test_rl_rerun_changes_only_the_learning_rate_and_steps(self):
        first, rerun = self.recipe, self.R.load_recipe("configs/round5_rl2_recipe.json")
        self.assertEqual(rerun["grpo"], {**first["grpo"], "lr": "3e-6", "steps": 180})
        same = set(first) - {"question", "change", "cost", "grpo"}
        self.assertEqual({k: rerun[k] for k in same}, {k: first[k] for k in same})

    def _rl_only(self, d, *, complete=True):
        from unittest import mock
        from scripts.train_state import write_complete
        saved, work, calls = Path(d) / "drive/r5_sft/final", Path(d) / "work", []
        saved.mkdir(parents=True)
        (saved / "model.safetensors").write_bytes(b"sft weights")
        write_complete(saved)
        if not complete:
            (saved / "model.safetensors").write_bytes(b"cut")

        def stage(cmd, **kw):
            calls.append((cmd, kw))
            (work / "grpo").mkdir()
            (work / "grpo/model.safetensors").write_bytes(b"rl")

        argv = ["x", "--data-dir", d, "--backup-dir", str(Path(d) / "drive/rl2"), "--recipe",
                "configs/round5_rl2_recipe.json", "--sft-from", str(saved), "--cap-minutes", "140"]
        with mock.patch.multiple(self.R, SFT_CKPT=work / "sft", GRPO_CKPT=work / "grpo", stream=stage,
                                 check_data=mock.DEFAULT, check_swift=mock.DEFAULT), mock.patch.object(sys, "argv", argv):
            self.R.main()
        return calls, work

    def test_rl_only_run_uses_the_saved_sft_model_and_never_retrains_it(self):
        with tempfile.TemporaryDirectory() as d:
            calls, work = self._rl_only(d)
            self.assertEqual(len(calls), 1)
            cmd, kw = calls[0]
            self.assertIn("scripts/colab_phase3_grpo.py", cmd)
            self.assertEqual(cmd[cmd.index("--lr") + 1], "3e-6")
            self.assertEqual(cmd[cmd.index("--backup-dir") + 1], str(Path(d) / "drive/rl2"))
            self.assertIsNotNone(kw["monitor"])
            self.assertEqual((work / "sft/final/model.safetensors").read_bytes(), b"sft weights")

    def test_rl_only_run_refuses_an_incomplete_saved_model(self):
        with tempfile.TemporaryDirectory() as d, self.assertRaises(SystemExit) as e:
            self._rl_only(d, complete=False)
        self.assertIn("complete", str(e.exception))

    def test_changed_dataset_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            for n in self.recipe["dataset"]["files"]:
                (Path(d) / n).write_text("{}\n")
            with self.assertRaises(SystemExit):
                self.R.check_data(self.recipe, Path(d))


@unittest.skipUnless(importlib.util.find_spec("torch"), "torch not installed")
class GenChunkTests(unittest.TestCase):
    def test_small_model_on_a_large_gpu_generates_one_step_and_its_spares_in_one_batch(self):
        from scripts.colab_phase3_grpo import generation_chunk
        self.assertEqual(generation_chunk(0.49, 39.5), 80)  # 40 scheduled answers and 40 spares
        self.assertEqual([generation_chunk(0.49, 22), generation_chunk(1.5, 39.5), generation_chunk(1.5, 22),
                          generation_chunk(3.1, 39.5), generation_chunk(3.1, 22)], [16, 20, 8, 10, 5])

    def test_spares_use_the_same_prompts_as_a_second_rollout_and_unused_ones_go_back(self):
        from scripts.colab_phase3_grpo import SpareGroups, refill_zero_variance_groups

        def step(prefetch):
            queues = {"ctx": list("dcba"), "algo": list("9876543210")}  # drawn from the end
            draw = lambda pool: queues[pool].pop()  # noqa: E731
            scored = []

            def score(groups):
                scored.extend(g["prob"] for g in groups)
                return [{**g, "rewards": [0.0, 0.0] if g["prob"] in "a13" else [0.0, 1.0]} for g in groups]

            make = lambda slots: [{"prob": p, "pool": n} for p, n in slots]  # noqa: E731
            slots = [(draw(n), n) for n in ("algo", "ctx", "algo")]
            if prefetch:
                spares = SpareGroups(make([(draw(n), n) for _, n in slots]), score)
                groups = score(make(slots))
                stats = refill_zero_variance_groups(groups, max_retries=1, draw=spares.draw, rollout=spares.rollout)
                spares.put_back(queues)
            else:
                groups = score(make(slots))
                stats = refill_zero_variance_groups(groups, max_retries=1, draw=draw, rollout=lambda x: score(make(x)))
            return groups, stats, scored, queues

        self.assertEqual(step(True), step(False))
        groups, stats, scored, queues = step(True)
        self.assertEqual([g["prob"] for g in groups], ["0", "b", "2"])
        self.assertEqual((stats["resampled_groups"], scored, queues["algo"][-1]), (2, ["0", "a", "1", "b", "2"], "3"))

    def test_finished_rows_are_reported_once_with_their_tokens_while_the_batch_goes_on(self):
        import torch
        from scripts.colab_phase3_grpo import FinishedRows
        seen, eos = [], 9
        crit = FinishedRows(prompt_len=2, eos_token_id=eos, on_done=lambda i, ids: seen.append((i, ids)), every=1)
        rows = torch.tensor([[1, 1, 5, 9, 9, 9], [9, 9, 6, 7, 8, 9], [1, 1, 5, 6, 7, 8]])  # row 1 has EOS in its prompt
        stops = [crit(rows[:, :n], None).tolist() for n in range(3, 7)]
        self.assertEqual(stops, [[False] * 3] * 4)  # never changes when generation stops
        self.assertEqual(seen, [(0, [5, 9]), (1, [6, 7, 8, 9])])

    def test_only_a_small_model_on_a_large_gpu_skips_gradient_checkpointing(self):
        from scripts.colab_phase3_grpo import needs_grad_checkpointing
        self.assertFalse(needs_grad_checkpointing(0.49, 39.5))
        self.assertTrue(all(needs_grad_checkpointing(*a) for a in ((0.49, 22), (1.5, 39.5), (3.1, 39.5))))


@unittest.skipUnless(importlib.util.find_spec("torch"), "torch not installed")
class SkipPublicEvalTests(unittest.TestCase):
    def test_grpo_skip_never_calls_the_benchmark_and_says_so(self):
        from scripts.colab_phase3_grpo import evaluate_or_skip
        with tempfile.TemporaryDirectory() as d:
            def boom():
                raise AssertionError("benchmark was called")
            rep = evaluate_or_skip(skip=True, tag="t", model_id="m", results_dir=Path(d), run_eval=boom)
            self.assertEqual(rep["evaluation"]["public_benchmarks"], "skipped")
            self.assertIn("skipped", (Path(d) / "t_summary.md").read_text())
            self.assertEqual(evaluate_or_skip(skip=False, tag="t", model_id="m", results_dir=Path(d),
                                              run_eval=lambda: {"ok": 1}), {"ok": 1})


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"),
                     "torch/transformers not installed")
class GrpoEndToEndTests(unittest.TestCase):
    """The real GRPO main() on CPU: tiny random model, a fake deterministic scorer, no Swift and no downloads."""

    def run_main(self, root: Path, name: str, *extra, crash_at=None):
        import torch
        from scripts import colab_phase3_grpo as G
        from tests.test_round4_matched_sft import CharTokenizer, tiny_model

        class Tok(CharTokenizer):
            padding_side = "left"

            def __call__(self, text, add_special_tokens=False, return_tensors=None, padding=False):
                if isinstance(text, str):
                    return super().__call__(text)
                from transformers import BatchEncoding
                ids = [[min(ord(c), 127) for c in t] for t in text]
                n = max(map(len, ids))
                return BatchEncoding({"input_ids": torch.tensor([[0] * (n - len(x)) + x for x in ids]),
                                      "attention_mask": torch.tensor([[0] * (n - len(x)) + [1] * len(x) for x in ids])})

            def decode(self, ids, skip_special_tokens=True):
                return "".join(chr(i) for i in ids if i)

        rows = [r3_pair(i, "context_unit" if i % 2 else "algo_unit")[1] for i in range(8)]
        (root / "rl.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        calls = {"n": 0}

        def score(pool, item, text, *, compile_reward=0.15):
            calls["n"] += 1
            if crash_at is not None and calls["n"] >= crash_at:
                raise RuntimeError("injected crash")
            return ((1.0, "pass"), (compile_reward, "compiled_only"), (0.0, "compile_error"))[
                hashlib.sha256(text.encode()).digest()[0] % 3]

        argv = ["grpo", "--sft-ckpt", "/fixture/sft", "--tag", "r5-grpo", "--rl-data", str(root / "rl.jsonl"),
                "--out-ckpt", str(root / name / "r5_grpo"), "--results-dir", str(root / name / "results"),
                "--backup-dir", str(root / f"drive_{name}"), "--steps", "4", "--prompts-per-step", "2",
                "--group-size", "4", "--max-new-tokens", "8", "--save-every", "1", "--workers", "1", "--lr", "1e-3",
                "--precision", "fp32_master_bf16", "--max-zero-var-retries", "1", "--skip-public-eval", *extra]
        no_bench = mock.Mock(side_effect=AssertionError("public benchmark called"))
        pool = mock.Mock(return_value=contextlib.nullcontext())
        with mock.patch.object(sys, "argv", argv), \
                mock.patch.object(G, "cuda_setup", lambda: (torch.device("cpu"), True, 22.0)), \
                mock.patch.object(G, "load_base_model", lambda m, dtype: tiny_model(dtype=dtype)), \
                mock.patch("transformers.AutoTokenizer.from_pretrained", lambda *a, **k: Tok()), \
                mock.patch.object(G, "LocalCompilePool", pool), \
                mock.patch.object(G, "swift_version", lambda backend: "fixture"), \
                mock.patch.object(G, "score_rollout", score), \
                mock.patch.object(G, "run_benchmark_eval", no_bench), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            G.main()
        no_bench.assert_not_called()
        self.assertEqual(pool.call_args.kwargs["compile_timeout_s"], 30)  # a slow compile must not stall a step for a minute
        return out.getvalue()

    def weights(self, d: Path):
        from safetensors.torch import load_file
        return load_file(d / "model.safetensors")

    def test_run_trains_skips_benchmarks_and_backs_up_a_resumable_final(self):
        import shutil
        import torch
        from scripts.round5_run import STEP_RE
        from tests.test_round4_matched_sft import tiny_model
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            out = self.run_main(root, "full")
            self.assertTrue(STEP_RE.search(out), "the monitor cannot read the trainer's real progress line")
            backup = root / "drive_full"
            rep = json.loads((backup / "results/r5-grpo.json").read_text())
            self.assertEqual(rep["evaluation"]["public_benchmarks"], "skipped")
            self.assertEqual((len(rep["grpo_logs"]), rep["precision"]), (4, "fp32_master_bf16"))
            full = self.weights(backup / "checkpoints/r5_grpo")
            start = tiny_model(dtype=torch.bfloat16).state_dict()
            self.assertTrue(any(not torch.equal(v, start[k]) for k, v in full.items()))

            # Lose the machine mid-run, then resume from the Drive state alone.
            with self.assertRaises(RuntimeError):
                self.run_main(root, "cut", crash_at=22)
            shutil.rmtree(root / "cut")
            self.run_main(root, "cut", "--resume", "require")
            again = self.weights(root / "drive_cut/checkpoints/r5_grpo")
            self.assertTrue(all(torch.equal(v, again[k]) for k, v in full.items()))

    def test_scoring_answers_while_others_generate_does_not_change_the_result(self):
        import torch
        from scripts import colab_phase3_grpo as G
        real, early = G.FinishedRows, []
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.run_main(root, "late")

            def every_token(n, eos, on_done):
                return real(n, eos, lambda i, ids: (early.append(i), on_done(i, ids)), every=1)
            with mock.patch.object(G, "FinishedRows", every_token):
                self.run_main(root, "early")
            self.assertTrue(early, "no answer ended early, so the test proves nothing")
            late, soon = (self.weights(root / f"drive_{n}/checkpoints/r5_grpo") for n in ("late", "early"))
            self.assertTrue(all(torch.equal(v, soon[k]) for k, v in late.items()))


def dev(lo, forms=(5, 5, 5), ref="control", cand="r5-grpo"):
    return {"candidate": cand, "reference": ref,
            "overall_pass_at_1_bootstrap": {"ci95_pp": [lo, 20.0], "delta_pp": 8.0},
            "by_form_delta_pp": dict(zip(("algorithm", "context_function", "context_type"), forms))}


def pub(lo, ref="stock", cand="r5-grpo"):
    return {"candidate": cand, "reference": ref,
            "humaneval_swift": {"bootstrap": {"ci95_pp": [lo, 12.0], "delta_pp": 6.0}}}


class DecisionTests(unittest.TestCase):
    def setUp(self):
        from eval.round5_decision import DecisionError, decide
        self.decide, self.Err = decide, DecisionError

    def test_outcomes(self):
        self.assertEqual(self.decide(dev(0.5), pub(0.5))["verdict"], "move_to_1.5b")
        self.assertEqual(self.decide(dev(0.5), pub(-0.1))["verdict"], "private_gain_only")
        self.assertEqual(self.decide(dev(0.0), pub(0.5))["verdict"], "stop_0.5b")
        self.assertEqual(self.decide(dev(-1.0), pub(-1.0))["verdict"], "stop_0.5b")

    def test_a_large_drop_on_one_task_form_fails_the_private_mark(self):
        self.assertEqual(self.decide(dev(0.5, forms=(20, 20, -10.1)), pub(0.5))["verdict"], "stop_0.5b")

    def test_wrong_model_or_reference_is_refused(self):
        for d, p in ((dev(1, ref="stock"), pub(1)), (dev(1), pub(1, ref="control")),
                     (dev(1, cand="r5-sft"), pub(1)), (dev(1), pub(1, cand="r5-sft"))):
            with self.assertRaises(self.Err):
                self.decide(d, p)


if __name__ == "__main__":
    unittest.main()
