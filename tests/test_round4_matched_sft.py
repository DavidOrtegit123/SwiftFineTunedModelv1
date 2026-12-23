"""Offline tests for the matched Design A SFT controls in scripts/colab_phase2_sft.py.

Covers track-weighted token loss (--context-loss-weight), resume binding of the new settings and the pinned revision,
resumable per-step track accounting, and --skip-public-eval. CPU only: fixture rows, a character tokenizer and a tiny
random Qwen2. No real data, tokenizer download, model download, benchmark or Swift call. Run with:
    uv run --offline --no-sync --with torch --with transformers python -m unittest tests.test_round4_matched_sft
"""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from scripts import train_state as T

try:
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM
    HAS_STACK = True
except ImportError:
    HAS_STACK = False

if HAS_STACK:
    from scripts import colab_phase2_sft as S

REV = "0123456789abcdef0123456789abcdef01234567"


class CharTokenizer:
    """ASCII characters as token ids; the chat template keeps the prompt an exact prefix of the conversation."""

    pad_token = eos_token = "\x00"
    pad_token_id = eos_token_id = 0

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, enable_thinking=False):
        text = "".join(f"<{m['role']}>{m['content']}\n" for m in messages)
        return text + ("<assistant>" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [min(ord(c), 127) for c in text]}

    def save_pretrained(self, d):
        (Path(d) / "tokenizer_fixture.json").write_text("{}")


def fixture_rows(n, *, prefix="fx"):
    rows = []
    for i in range(n):
        track = S.TRACK_CONTEXT if i % 3 == 0 else S.TRACK_ALGORITHM
        body = "x" * (6 + (i * 7) % 40)
        rows.append({"id": f"{prefix}_{i:02d}", "track": track, "system": "Write Swift.",
                     "user": f"Task {i} on {track}", "assistant": f"func f{i}() -> String {{ \"{body}\" }}"})
    return rows


def tiny_model(seed=1234, dtype=None):
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=128, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                      num_attention_heads=2, num_key_value_heads=1, tie_word_embeddings=True,
                      max_position_embeddings=512)
    m = Qwen2ForCausalLM(cfg)
    return m.to(dtype) if dtype is not None else m


# ---------------------------------------------------------------- weights

class TrackWeightTests(unittest.TestCase):
    def test_weight_one_reproduces_token_weighting_exactly(self):
        for counts in ([5, 17, 3], [1], [912, 2005, 77, 4], list(range(1, 28))):
            self.assertEqual(T.track_token_weights(counts, [1.0] * len(counts)),
                             T.micro_batch_weights(counts, "token"))
            self.assertEqual(T.track_token_weights(counts, [1] * len(counts)),
                             T.micro_batch_weights(counts, "token"))

    def test_weights_are_label_count_times_multiplier_over_the_actual_step(self):
        counts, mult = [10, 20, 30], [1.0, 1.5, 1.0]
        w = T.track_token_weights(counts, mult)
        self.assertEqual(w, [10 / 70.0, 30 / 70.0, 30 / 70.0])
        self.assertAlmostEqual(sum(w), 1.0)

    def test_rejections(self):
        for bad in (float("nan"), float("inf"), -float("inf"), 0.0, -1.0, True, "1.5", None):
            with self.assertRaises(ValueError, msg=repr(bad)):
                T.track_token_weights([3, 4], [1.0, bad])
        for bad in (0, -2, 1.5, True):
            with self.assertRaises(ValueError, msg=repr(bad)):
                T.track_token_weights([3, bad], [1.0, 1.0])
        with self.assertRaises(ValueError):
            T.track_token_weights([3, 4], [1.0])
        self.assertEqual(T.track_token_weights([], []), [])


@unittest.skipUnless(HAS_STACK, "torch/transformers not installed")
class MatchedArgsTests(unittest.TestCase):
    def args(self, **kw):
        base = dict(context_loss_weight=1.5, loss_weighting="token", micro_batch=1)
        base.update(kw)
        return SimpleNamespace(**base)

    def test_track_loss_weights(self):
        self.assertEqual(S.track_loss_weights(1), {"algo_unit": 1.0, "context_unit": 1.0})
        self.assertEqual(S.track_loss_weights(1.5), {"algo_unit": 1.0, "context_unit": 1.5})
        for bad in (float("nan"), float("inf"), 0, -1.5):
            with self.assertRaises(ValueError):
                S.track_loss_weights(bad)

    def test_matched_mode_requires_token_averaging_and_micro_batch_one(self):
        S.check_matched_args(self.args())
        S.check_matched_args(self.args(context_loss_weight=None, micro_batch=4, loss_weighting="micro_batch"))
        for kw in ({"micro_batch": 2}, {"loss_weighting": "micro_batch"}, {"context_loss_weight": float("nan")},
                   {"context_loss_weight": 0.0}, {"context_loss_weight": float("inf")}):
            with self.assertRaises(SystemExit, msg=kw):
                S.check_matched_args(self.args(**kw))

    def test_revision_must_be_a_full_commit_hash(self):
        S.check_revision(None)
        S.check_revision(REV)
        for bad in ("main", REV[:12], REV.upper(), REV + "0", ""):
            with self.assertRaises(SystemExit, msg=bad):
                S.check_revision(bad)

    def test_missing_or_unknown_tracks_are_refused(self):
        rows = fixture_rows(4)
        self.assertEqual(S.row_tracks(rows), [r["track"] for r in rows])
        for bad in ({}, {"track": "algorithm"}, {"track": None}, {"track": "sealed_test"}):
            broken = [dict(r) for r in rows]
            broken[2].pop("track")
            broken[2].update(bad)
            with self.assertRaises(ValueError) as cm:
                S.row_tracks(broken)
            self.assertIn("row 2", str(cm.exception))

    def test_strict_tokenization_refuses_skipped_rows_and_default_still_skips(self):
        rows = fixture_rows(3)
        long_row = dict(rows[1], assistant="y" * 400)
        empty_row = dict(rows[2], assistant="ok")
        for bad in (long_row, empty_row):
            data = [rows[0], bad]
            out = S.tokenize_sft_examples(data, CharTokenizer(), max_seq_len=256)
            self.assertEqual(len(out), 1)
            self.assertIsInstance(out[0], tuple)
            with self.assertRaises(ValueError) as cm:
                S.tokenize_sft_examples(data, CharTokenizer(), max_seq_len=256, strict=True)
            self.assertIn("SFT example 1", str(cm.exception))
        self.assertEqual(S.tokenize_sft_examples(rows, CharTokenizer(), strict=True),
                         S.tokenize_sft_examples(rows, CharTokenizer()))


# ---------------------------------------------------------------- plan, shuffle alignment, accounting

@unittest.skipUnless(HAS_STACK, "torch/transformers not installed")
class PlanTests(unittest.TestCase):
    def setUp(self):
        self.rows = fixture_rows(10)
        self.data = S.tokenize_sft_examples(self.rows, CharTokenizer(), strict=True)
        self.tracks = S.row_tracks(self.rows)
        self.ids = [r["id"] for r in self.rows]

    def plan(self, w=1.5, seed=42, epochs=3, eff=4):
        return S.plan_matched_steps(self.data, self.tracks, S.track_loss_weights(w), seed=seed, epochs=epochs,
                                    eff_batch=eff, ids=self.ids)

    def test_steps_follow_epoch_order_with_partial_final_steps(self):
        plan = self.plan()
        self.assertEqual(len(plan), 9)  # ceil(10 / 4) = 3 steps per epoch
        self.assertEqual([s["step"] for s in plan], list(range(1, 10)))
        for epoch in (1, 2, 3):
            steps = [s for s in plan if s["epoch"] == epoch]
            self.assertEqual([len(s["index"]) for s in steps], [4, 4, 2])
            self.assertEqual([s["batch_start"] for s in steps], [0, 4, 8])
            self.assertEqual(sum((s["index"] for s in steps), []), T.epoch_order(10, 42, epoch))

    def test_track_and_id_metadata_stay_aligned_through_the_shuffle(self):
        for s in self.plan(seed=7):
            for k, i in enumerate(s["index"]):
                self.assertEqual(s["id"][k], self.rows[i]["id"])
                self.assertEqual(s["track"][k], self.rows[i]["track"])
                self.assertEqual(s["labels"][k], T.shifted_label_count(self.data[i][1]))
                self.assertEqual(s["tokens"][k], len(self.data[i][0]))
                self.assertTrue(s["id"][k].endswith(f"{i:02d}"))

    def test_step_weights_and_contributions(self):
        for s in self.plan(w=1.5):
            mult = [1.5 if t == S.TRACK_CONTEXT else 1.0 for t in s["track"]]
            self.assertEqual(s["denominator"], sum(c * m for c, m in zip(s["labels"], mult)))
            for k, w in enumerate(s["weights"]):
                self.assertAlmostEqual(w, s["labels"][k] * mult[k] / s["denominator"], places=15)
            self.assertAlmostEqual(sum(s["contribution_by_track"].values()), 1.0, places=12)
            self.assertEqual(sum(s["labels_by_track"].values()), sum(s["labels"]))
        for s in self.plan(w=1.0):
            self.assertEqual(s["weights"], T.micro_batch_weights(s["labels"], "token"))

    def test_summary_counts(self):
        p1, p15 = self.plan(w=1.0), self.plan(w=1.5)
        a, b = S.summarize_matched_plan(p1), S.summarize_matched_plan(p15)
        labels = sum(T.shifted_label_count(l) for _, l in self.data)
        ctx = sum(T.shifted_label_count(l) for (_, l), t in zip(self.data, self.tracks) if t == S.TRACK_CONTEXT)
        self.assertEqual((a["steps"], a["rows"], a["labels"]), (9, 30, 3 * labels))
        self.assertEqual(a["tokens"], b["tokens"])
        self.assertEqual(a["sum_step_denominators"], 3 * labels)
        self.assertEqual(b["sum_step_denominators"], 3 * (labels - ctx) + 1.5 * 3 * ctx)
        self.assertGreater(b["mean_step_context_share"], a["mean_step_context_share"])
        self.assertEqual(a["final_step_rows_by_epoch"], {"1": 2, "2": 2, "3": 2})

    def test_metadata_must_align(self):
        with self.assertRaises(ValueError):
            S.plan_matched_steps(self.data, self.tracks[:-1], S.track_loss_weights(1.5), seed=1, epochs=1,
                                 eff_batch=4)
        with self.assertRaises(ValueError):
            S.plan_matched_steps(self.data, self.tracks, S.track_loss_weights(1.5), seed=1, epochs=1,
                                 eff_batch=4, ids=self.ids[:3])

    def test_zero_shifted_labels_are_refused(self):
        data = list(self.data)
        ids, labs = data[3]
        data[3] = (ids, [-100] * len(labs))
        with self.assertRaises(ValueError):
            S.plan_matched_steps(data, self.tracks, S.track_loss_weights(1.0), seed=42, epochs=1, eff_batch=4)

    def test_restore_accounting(self):
        plan = self.plan()
        saved = json.loads(json.dumps({"track_accounting": plan[:4]}))  # floats survive the JSON round trip
        self.assertEqual(S.restore_track_accounting(saved, plan, 4), plan[:4])
        self.assertEqual(S.restore_track_accounting({"track_accounting": []}, plan, 0), [])
        for meta, step in (({}, 0), (saved, 3), (saved, 5)):
            with self.assertRaises(T.ResumeMismatch):
                S.restore_track_accounting(meta, plan, step)
        tampered = json.loads(json.dumps(saved))
        tampered["track_accounting"][2]["weights"][0] += 1e-9
        with self.assertRaises(T.ResumeMismatch):
            S.restore_track_accounting(tampered, plan, 4)
        other = self.plan(w=1.0)
        with self.assertRaises(T.ResumeMismatch):
            S.restore_track_accounting({"track_accounting": other[:4]}, plan, 4)


# ---------------------------------------------------------------- fingerprints

@unittest.skipUnless(HAS_STACK, "torch/transformers not installed")
class FingerprintTests(unittest.TestCase):
    def args(self, **kw):
        base = dict(base_model="Qwen/Qwen2.5-Coder-0.5B-Instruct", thinking="off", epochs=3, lr=2e-5,
                    micro_batch=1, grad_accum=32, max_seq_len=2048, lora=False, lora_r=64, lora_alpha=128.0,
                    lora_dropout=0.0, seed=42, loss_weighting="token", base_revision=None,
                    context_loss_weight=None, skip_public_eval=False)
        base.update(kw)
        return SimpleNamespace(**base)

    def fp(self, **kw):
        return T.fingerprint(S.run_fingerprint_config(self.args(**kw), precision="fp32_master_bf16",
                                                      train_sha="a" * 64, val_sha="b" * 64))

    def test_legacy_fingerprint_is_unchanged(self):
        a = self.args()
        legacy = T.fingerprint({
            "kind": "sft", "base_model": str(a.base_model), "sft_train_sha256": "a" * 64, "sft_val_sha256": "b" * 64,
            "precision": "fp32_master_bf16", **{k: getattr(a, k) for k in S.RUN_FP_ARGS},
        })
        self.assertEqual(self.fp(), legacy)
        bare = SimpleNamespace(**{k: getattr(a, k) for k in ("base_model", *S.RUN_FP_ARGS)})  # older callers
        self.assertEqual(T.fingerprint(S.run_fingerprint_config(bare, precision="fp32_master_bf16",
                                                                train_sha="a" * 64, val_sha="b" * 64)), legacy)

    def test_new_settings_are_bound(self):
        fps = {self.fp(), self.fp(context_loss_weight=1.0), self.fp(context_loss_weight=1.5),
               self.fp(base_revision=REV), self.fp(base_revision=REV[::-1]), self.fp(skip_public_eval=True)}
        self.assertEqual(len(fps), 6)
        self.assertEqual(self.fp(context_loss_weight=1), self.fp(context_loss_weight=1.0))


# ---------------------------------------------------------------- gradients

@unittest.skipUnless(HAS_STACK, "torch/transformers not installed")
class GradientTests(unittest.TestCase):
    def setUp(self):
        rows = fixture_rows(7)
        self.data = S.tokenize_sft_examples(rows, CharTokenizer(), strict=True)
        self.tracks = S.row_tracks(rows)
        self.assertGreater(len({len(x[0]) for x in self.data}), 3)  # unequal lengths

    def grads(self, model):
        return [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]

    def trainer_grads(self, items, weights):
        import contextlib

        model = tiny_model()
        S.accumulate_weighted_backward(model, [[x] for x in items], weights, 0, torch.device("cpu"),
                                       contextlib.nullcontext)
        return self.grads(model)

    def direct_grads(self, items, mult):
        model = tiny_model()
        num, den = 0.0, 0.0
        for (ids, labs), m in zip(items, mult):
            logits = model(input_ids=torch.tensor([ids])).logits[0, :-1].float()
            target = torch.tensor(labs[1:])
            num = num + m * torch.nn.functional.cross_entropy(logits, target, ignore_index=-100, reduction="sum")
            den += m * int((target != -100).sum())
        (num / den).backward()
        return self.grads(model)

    def test_weighted_gradient_equals_direct_masked_token_mean(self):
        for w in (1.0, 1.5):
            weights_by_track = S.track_loss_weights(w)
            for rows in ([0, 1, 2, 3], [4, 5, 6]):  # a full step and a partial one
                items = [self.data[i] for i in rows]
                mult = [weights_by_track[self.tracks[i]] for i in rows]
                labels = [T.shifted_label_count(l) for _, l in items]
                g_acc = self.trainer_grads(items, T.track_token_weights(labels, mult))
                g_dir = self.direct_grads(items, mult)
                self.assertEqual(len(g_acc), len(g_dir))
                for a, b in zip(g_acc, g_dir):
                    self.assertTrue(torch.allclose(a, b, atol=1e-6, rtol=1e-5), (w, rows, (a - b).abs().max()))

    def test_weight_one_reproduces_legacy_token_gradients_bit_exactly(self):
        items = self.data[:5]
        labels = [T.shifted_label_count(l) for _, l in items]
        g_new = self.trainer_grads(items, T.track_token_weights(labels, [1.0] * len(items)))
        g_old = self.trainer_grads(items, T.micro_batch_weights(labels, "token"))
        for a, b in zip(g_new, g_old):
            self.assertTrue(torch.equal(a, b))


# ---------------------------------------------------------------- end to end through main() on CPU

class Crash(RuntimeError):
    pass


@unittest.skipUnless(HAS_STACK, "torch/transformers not installed")
class MainTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        self.data = self.root / "data"
        self.data.mkdir()
        self.write_data(fixture_rows(10), fixture_rows(4, prefix="dev"))
        self.model_calls, self.tok_calls, self.bench_calls = [], [], []

    def tearDown(self):
        self._td.cleanup()

    def write_data(self, train, val, d=None):
        d = d or self.data
        for name, rows in (("sft_train.jsonl", train), ("sft_val.jsonl", val)):
            (d / name).write_text("".join(json.dumps(r) + "\n" for r in rows))

    def load_model(self, model_id, dtype, revision=None):
        self.model_calls.append((str(model_id), revision))
        return tiny_model(dtype=dtype)

    def load_tokenizer(self, name, **kw):
        self.tok_calls.append((str(name), kw.get("revision")))
        return CharTokenizer()

    def run_main(self, name, *extra, weight="1.5", crash_at=None, bench=None, data=None, val_losses=None,
                 backward=None):
        """`val_losses` replaces the measured validation losses in call order and keeps the weights each one saw in
        `self.seen`. `backward` replaces the backward pass."""
        argv = ["--base-model", "Qwen/fixture-0.5B", "--tag", name, "--data-dir", str(data or self.data),
                "--ckpt-dir", str(self.root / name / "ckpt"), "--results-dir", str(self.root / name / "results"),
                "--epochs", "2", "--lr", "5e-3", "--micro-batch", "1", "--grad-accum", "4",
                "--save-every-steps", "1", "--precision", "fp32_master_bf16", "--workers", "1"]
        if weight is not None:
            argv += ["--context-loss-weight", weight]
        argv += list(extra)
        clip = torch.nn.utils.clip_grad_norm_
        calls = {"n": 0}

        def clip_maybe_crash(*a, **kw):
            calls["n"] += 1
            if crash_at is not None and calls["n"] == crash_at:
                raise Crash("injected crash")
            return clip(*a, **kw)

        def no_bench(*a, **kw):
            self.bench_calls.append(kw)
            if bench is None:
                raise AssertionError("public benchmark called")
            return bench(*a, **kw)

        self.seen, losses = [], iter(val_losses or ())
        real_val = S.evaluate_val_loss

        def val_loss(model, *a, **kw):
            if val_losses is None:
                return real_val(model, *a, **kw)
            self.seen.append({k: v.detach().clone() for k, v in model.state_dict().items()})
            return next(losses)

        with mock.patch.object(S, "cuda_setup", lambda: (torch.device("cpu"), True, 80.0)), \
                mock.patch.object(S, "evaluate_val_loss", val_loss), \
                mock.patch.object(S, "accumulate_weighted_backward", backward or S.accumulate_weighted_backward), \
                mock.patch.object(S, "load_base_model", self.load_model), \
                mock.patch("transformers.AutoTokenizer.from_pretrained", self.load_tokenizer), \
                mock.patch.object(S, "run_benchmark_eval", no_bench), \
                mock.patch("torch.nn.utils.clip_grad_norm_", clip_maybe_crash):
            S.main(argv)
        return self.root / name

    def final_state(self, run):
        d = T.resolve_dir(run / "ckpt" / "state")
        return torch.load(d / T.STATE_FILE, map_location="cpu", weights_only=False)["trainable"], \
            json.loads((d / T.META_FILE).read_text())

    def plan(self, w):
        rows = [json.loads(l) for l in (self.data / "sft_train.jsonl").read_text().splitlines()]
        data = S.tokenize_sft_examples(rows, CharTokenizer(), strict=True)
        return S.plan_matched_steps(data, S.row_tracks(rows), S.track_loss_weights(w), seed=42, epochs=2,
                                    eff_batch=4, ids=[r["id"] for r in rows])

    def assert_checkpoint_is(self, ckpt, weights):
        from safetensors.torch import load_file
        saved = load_file(str(ckpt / "model.safetensors"))
        self.assertTrue(saved)
        for k, v in saved.items():
            self.assertTrue(torch.equal(v, weights[k].to(v.dtype)), k)

    def test_skip_public_eval_saves_and_backs_up_the_epoch_with_the_lowest_validation_loss(self):
        backup = self.root / "drive"
        run = self.run_main("arm", "--skip-public-eval", "--backup-dir", str(backup), val_losses=[3.0, 1.0, 2.0])
        self.assertEqual(self.bench_calls, [])
        epoch_1, epoch_2 = self.seen[1:]
        self.assertTrue(any(not torch.equal(epoch_1[k].bfloat16(), epoch_2[k].bfloat16()) for k in epoch_1))
        for root in (run / "ckpt", backup / "checkpoints" / "ckpt"):
            self.assert_checkpoint_is(root / "best", epoch_1)
            self.assert_checkpoint_is(root / "final", epoch_2)
        rep = json.loads((run / "results" / "arm.json").read_text())
        self.assertEqual(rep["checkpoint"], "final")
        self.assertEqual(rep["best_checkpoint"], {"epoch": 1, "val_loss": 1.0})
        self.assertEqual(rep["evaluation"]["best_checkpoint_selection"], "validation_loss")

    def test_best_epoch_survives_a_crash_and_resume(self):
        with self.assertRaises(Crash):
            self.run_main("cut", "--skip-public-eval", crash_at=5, val_losses=[3.0, 1.0])
        epoch_1 = self.seen[1]
        run = self.run_main("cut", "--skip-public-eval", "--resume", "require", val_losses=[2.0])
        self.assert_checkpoint_is(run / "ckpt" / "best", epoch_1)
        rep = json.loads((run / "results" / "cut.json").read_text())
        self.assertEqual(rep["best_checkpoint"], {"epoch": 1, "val_loss": 1.0})

    def assert_stops_at_step_3(self, name, **kw):
        with self.assertRaises(S.NonFiniteTraining) as e:
            self.run_main(name, "--skip-public-eval", **kw)
        weights, meta = self.final_state(self.root / name)
        self.assertEqual(meta["global_step"], 2)  # the last good state is kept
        self.assertTrue(all(torch.isfinite(v).all() for v in weights.values()))
        self.assertFalse((self.root / name / "ckpt" / "final").exists())
        return str(e.exception)

    def test_non_finite_loss_or_gradient_stops_before_the_weights_change(self):
        real = S.accumulate_weighted_backward
        for bad in (math.nan, math.inf):
            calls = {"loss": 0, "grad": 0}

            def bad_loss(*a, **kw):
                calls["loss"] += 1
                loss = real(*a, **kw)
                return bad if calls["loss"] == 3 else loss

            def bad_grad(model, *a, **kw):
                calls["grad"] += 1
                loss = real(model, *a, **kw)
                if calls["grad"] == 3:
                    next(p for p in model.parameters() if p.grad is not None).grad.view(-1)[0] = bad
                return loss

            self.assertIn("loss", self.assert_stops_at_step_3(f"loss{bad}", backward=bad_loss))
            self.assertIn("gradient", self.assert_stops_at_step_3(f"grad{bad}", backward=bad_grad))

    def test_non_finite_validation_loss_stops_without_saving_a_best(self):
        for losses in ([math.nan], [3.0, math.nan]):
            name = f"val{len(losses)}"
            with self.assertRaises(S.NonFiniteTraining):
                self.run_main(name, "--skip-public-eval", val_losses=losses)
            self.assertFalse((self.root / name / "ckpt" / "best").exists())
            self.assertFalse((self.root / name / "ckpt" / "final").exists())

    def test_skip_public_eval_never_reports_a_stale_best(self):
        run, backup = self.root / "arm", self.root / "drive"
        # No epoch beats the starting loss. A stale best checkpoint and stale benchmark summaries from an earlier run.
        T.atomic_write_dir(run / "ckpt" / "best", lambda d: (d / "config.json").write_text("{}"))
        (run / "results").mkdir(parents=True)
        (run / "results" / "arm_summary.md").write_text("SE p@1=99.0% stale")
        (backup / "results").mkdir(parents=True)
        (backup / "results" / "arm_summary.md").write_text("SE p@1=99.0% stale")
        self.run_main("arm", "--skip-public-eval", "--backup-dir", str(backup), "--base-revision", REV,
                      val_losses=[1.0, 2.0, 3.0])

        self.assertEqual(self.bench_calls, [])
        self.assertEqual(self.model_calls, [("Qwen/fixture-0.5B", REV)])  # no checkpoint reload for evaluation
        self.assertEqual(self.tok_calls, [("Qwen/fixture-0.5B", REV)])
        rep = json.loads((run / "results" / "arm.json").read_text())
        self.assertEqual(rep["evaluation"]["public_benchmarks"], "skipped")
        self.assertIsNone(rep["best_checkpoint"])
        self.assertEqual((rep["checkpoint"], rep["model_id"]), ("final", "Qwen/fixture-0.5B::SFT(final)"))
        self.assertEqual(rep["base_revision"], REV)
        self.assertEqual([h["epoch"] for h in rep["sft_history"]], [0, 1, 2])
        self.assertNotIn("benchmarks", rep)
        for summary in (run / "results" / "arm_summary.md", backup / "results" / "arm_summary.md"):
            self.assertNotIn("stale", summary.read_text())
            self.assertIn("skipped", summary.read_text())
        self.assertEqual(json.loads((backup / "results" / "arm.json").read_text()), rep)

        final_backup = backup / "checkpoints" / "ckpt" / "final"
        self.assertTrue(T.is_complete(final_backup))
        self.assertTrue((final_backup / "model.safetensors").is_file())
        self.assertFalse((backup / "checkpoints" / "ckpt" / "best").exists())
        self.assertEqual((run / "ckpt" / "best" / "config.json").read_text(), "{}")  # untouched, never selected

        acc = json.loads((run / "results" / "arm_track_accounting.json").read_text())
        self.assertEqual(acc["steps"], json.loads(json.dumps(self.plan(1.5))))
        self.assertEqual(acc["weights"], {"algo_unit": 1.0, "context_unit": 1.5})
        self.assertEqual(rep["track_loss"]["summary"], acc["summary"])
        self.assertTrue((backup / "results" / "arm_track_accounting.json").is_file())
        text = (run / "results" / "arm_track_accounting.json").read_text()
        self.assertNotIn("Task ", text)  # ids and counts only, no prompt text
        self.assertNotIn("func ", text)

    def test_resume_after_crash_matches_uninterrupted_run_and_accounting(self):
        full = self.run_main("full", "--skip-public-eval")
        with self.assertRaises(Crash):
            self.run_main("cut", "--skip-public-eval", crash_at=3)
        _, meta = self.final_state(self.root / "cut")
        self.assertEqual(meta["global_step"], 2)
        self.assertEqual(meta["track_accounting"], json.loads(json.dumps(self.plan(1.5)[:2])))
        cut = self.run_main("cut", "--skip-public-eval", "--resume", "require")

        (wa, ma), (wb, mb) = self.final_state(full), self.final_state(cut)
        self.assertEqual(set(wa), set(wb))
        for k in wa:
            self.assertTrue(torch.equal(wa[k], wb[k]), k)
        self.assertEqual(ma["track_accounting"], mb["track_accounting"])
        self.assertEqual(ma["history"], mb["history"])
        acc_a = json.loads((full / "results" / "full_track_accounting.json").read_text())
        acc_b = json.loads((cut / "results" / "cut_track_accounting.json").read_text())
        self.assertEqual(acc_a["steps"], acc_b["steps"])
        self.assertEqual(len(acc_b["steps"]), 6)

    def test_resume_refuses_changed_settings_and_tampered_accounting(self):
        with self.assertRaises(Crash):
            self.run_main("arm", "--skip-public-eval", "--base-revision", REV, crash_at=3)
        for extra, weight in ((("--skip-public-eval", "--base-revision", REV), "1.0"),
                              (("--skip-public-eval",), "1.5"),
                              (("--base-revision", REV), "1.5"),
                              (("--skip-public-eval", "--base-revision", REV), None)):
            with self.assertRaises(T.ResumeMismatch, msg=(extra, weight)):
                self.run_main("arm", *extra, "--resume", "require", weight=weight)
        d = T.resolve_dir(self.root / "arm" / "ckpt" / "state")
        meta = json.loads((d / T.META_FILE).read_text())
        meta["track_accounting"][1]["index"].reverse()
        (d / T.META_FILE).write_text(json.dumps(meta, sort_keys=True))
        T.write_complete(d)
        with self.assertRaises(T.ResumeMismatch):
            self.run_main("arm", "--skip-public-eval", "--base-revision", REV, "--resume", "require")

    def test_weight_one_matches_legacy_token_run_and_dev_loss_is_unweighted(self):
        legacy = self.run_main("legacy", "--skip-public-eval", weight=None)
        one = self.run_main("one", "--skip-public-eval", weight="1")
        onehalf = self.run_main("onehalf", "--skip-public-eval", weight="1.5")
        (wl, ml), (w1, m1), (w15, m15) = self.final_state(legacy), self.final_state(one), self.final_state(onehalf)
        for k in wl:
            self.assertTrue(torch.equal(wl[k], w1[k]), k)
        self.assertEqual(ml["history"], m1["history"])
        self.assertNotIn("track_accounting", ml)
        self.assertTrue(any(not torch.equal(w1[k], w15[k]) for k in w1))  # the multiplier is really applied
        self.assertEqual(m1["history"][0], m15["history"][0])  # same model, same unweighted dev loss

        val_rows = [json.loads(l) for l in (self.data / "sft_val.jsonl").read_text().splitlines()]
        val = S.tokenize_sft_examples(val_rows, CharTokenizer(), strict=True)
        model = tiny_model()
        direct_num = direct_den = 0.0
        with torch.no_grad(), torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            for ids, labs in val:
                logits = model(input_ids=torch.tensor([ids])).logits[0, :-1].float()
                target = torch.tensor(labs[1:])
                direct_num += float(torch.nn.functional.cross_entropy(logits, target, ignore_index=-100,
                                                                      reduction="sum"))
                direct_den += int((target != -100).sum())
        self.assertAlmostEqual(m15["history"][0]["val_loss"], direct_num / direct_den, places=3)
        for h1, h15 in zip(m1["history"][1:], m15["history"][1:]):
            self.assertTrue(math.isfinite(h1["val_loss"]) and math.isfinite(h15["val_loss"]))

    def test_matched_mode_rejects_bad_rows_before_training(self):
        rows = fixture_rows(10)
        rows[4].pop("track")
        bad = self.root / "bad"
        bad.mkdir()
        self.write_data(rows, fixture_rows(4, prefix="dev"), bad)
        with self.assertRaises(ValueError):
            self.run_main("bad", "--skip-public-eval", data=bad)
        rows = fixture_rows(10)
        rows[6]["assistant"] = "z" * 3000
        self.write_data(rows, fixture_rows(4, prefix="dev"), bad)
        with self.assertRaises(ValueError):
            self.run_main("bad", "--skip-public-eval", data=bad)
        self.assertEqual(self.model_calls, [])
        with self.assertRaises(SystemExit):
            self.run_main("bad", "--micro-batch", "2", "--skip-public-eval")
        with self.assertRaises(SystemExit):
            self.run_main("bad", "--loss-weighting", "micro_batch", "--skip-public-eval")

    def test_legacy_default_still_evaluates_best_or_final_and_backs_it_up(self):
        def bench(model, tokenizer, *, tag, model_id, results_dir, **kw):
            results_dir.mkdir(parents=True, exist_ok=True)
            (results_dir / f"{tag}_summary.md").write_text("fake summary")
            (results_dir / f"{tag}.json").write_text("{}")
            return {"benchmarks": {"swifteval": {"pass_at_1": 0.0}}, "model_id": model_id}

        backup = self.root / "drive"
        run = self.run_main("legacy", "--backup-dir", str(backup), weight=None, bench=bench)
        self.assertEqual(len(self.bench_calls), 1)
        rep = json.loads((run / "results" / "legacy.json").read_text())
        self.assertNotIn("evaluation", rep)
        self.assertNotIn("track_loss", rep)
        self.assertNotIn("base_revision", rep)
        self.assertEqual(rep["sft_loss_weighting"], "token")
        self.assertIn("benchmarks", rep)
        eval_name = "best" if T.resolve_checkpoint_dir(run / "ckpt" / "best") is not None else "final"
        self.assertEqual(self.bench_calls[0]["model_id"], f"Qwen/fixture-0.5B::SFT({eval_name})")
        self.assertTrue(T.is_complete(backup / "checkpoints" / "ckpt" / eval_name))
        self.assertEqual((backup / "results" / "legacy_summary.md").read_text(), "fake summary")
        self.assertEqual(self.model_calls[0], ("Qwen/fixture-0.5B", None))
        self.assertEqual(self.tok_calls, [("Qwen/fixture-0.5B", None)])
        self.assertFalse((run / "results" / "legacy_track_accounting.json").exists())


if __name__ == "__main__":
    unittest.main()
