"""Tests for training-script review fixes 1-4 (offline; no training, GPU or Swift execution).

1. Crash-safe resumable state (atomic directories, state save/load, deterministic order and queues).
2. Backup mirror that never deletes the previous backup first.
3. Per-job secret pass marker in GRPO reward and benchmark scoring.
4. Token-weighted SFT gradient accumulation.

Torch-dependent checks are skipped when torch is not installed (it is not in the local uv environment).
"""
from __future__ import annotations

import json
import pickle
import random
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from eval import benchmarks as B
from scripts import train_state as T

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

REPO = Path(__file__).resolve().parents[1]


def pk_save(obj, path):
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def pk_load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def tree(d: Path) -> dict[str, bytes]:
    return {str(p.relative_to(d)): p.read_bytes() for p in sorted(d.rglob("*")) if p.is_file()}


class TmpCase(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)

    def tearDown(self):
        self._td.cleanup()

    def make(self, d: Path, files: dict[str, str], complete=True) -> Path:
        d.mkdir(parents=True, exist_ok=True)
        for k, v in files.items():
            (d / k).parent.mkdir(parents=True, exist_ok=True)
            (d / k).write_text(v)
        if complete:
            T.write_complete(d)
        return d


# ---------------------------------------------------------------- 1. atomic directories and resumable state

class AtomicDirTests(TmpCase):
    def test_complete_marker_detects_missing_or_changed_files(self):
        d = self.make(self.tmp / "a", {"w.bin": "abc", "sub/x": "1"})
        self.assertTrue(T.is_complete(d))
        (d / "w.bin").write_text("abcd")
        self.assertFalse(T.is_complete(d))
        self.assertFalse(T.is_complete(self.make(self.tmp / "b", {"w.bin": "x"}, complete=False)))

    def test_atomic_write_replaces_and_cleans_up(self):
        dst = self.tmp / "ckpt"
        T.atomic_write_dir(dst, lambda t: (t / "v").write_text("1"))
        T.atomic_write_dir(dst, lambda t: (t / "v").write_text("2"))
        self.assertEqual((dst / "v").read_text(), "2")
        self.assertEqual(sorted(p.name for p in self.tmp.iterdir()), ["ckpt"])

    def test_failed_build_keeps_previous_copy(self):
        dst = self.tmp / "ckpt"
        T.atomic_write_dir(dst, lambda t: (t / "v").write_text("1"))

        def boom(t):
            (t / "v").write_text("half")
            raise OSError("disk full")

        with self.assertRaises(OSError):
            T.atomic_write_dir(dst, boom)
        self.assertEqual((T.resolve_dir(dst) / "v").read_text(), "1")
        T.atomic_write_dir(dst, lambda t: (t / "v").write_text("3"))  # the stale temp dir is cleaned
        self.assertEqual(sorted(p.name for p in self.tmp.iterdir()), ["ckpt"])

    def test_crash_mid_swap_resolves_to_old_copy(self):
        dst = self.tmp / "ckpt"
        T.atomic_write_dir(dst, lambda t: (t / "v").write_text("1"))
        dst.rename(self.tmp / "ckpt.old")  # simulate a crash between the two renames
        self.assertEqual(T.resolve_dir(dst), self.tmp / "ckpt.old")
        T.atomic_write_dir(dst, lambda t: (t / "v").write_text("2"))
        self.assertEqual((T.resolve_dir(dst) / "v").read_text(), "2")
        self.assertFalse((self.tmp / "ckpt.old").exists())

    def test_incomplete_tmp_is_never_installed(self):
        tmp = self.make(self.tmp / "t", {"v": "1"}, complete=False)
        with self.assertRaises(RuntimeError):
            T.replace_dir(tmp, self.tmp / "dst")


class StateTests(TmpCase):
    def meta(self, fp="fp1", step=3):
        return {"kind": "grpo", "fingerprint": fp, "step": step, "logs": [{"step": 1}]}

    def test_roundtrip(self):
        dst = self.tmp / "state"
        T.save_train_state(dst, tensors={"w": [1, 2]}, meta=self.meta(), saver=pk_save)
        tensors, meta = T.load_train_state(dst, expected_fingerprint="fp1", loader=pk_load)
        self.assertEqual(tensors, {"w": [1, 2]})
        self.assertEqual((meta["step"], meta["format"]), (3, T.FORMAT))

    def test_missing_state_returns_none(self):
        self.assertIsNone(T.load_train_state(self.tmp / "none", expected_fingerprint="fp1", loader=pk_load))

    def test_different_configuration_is_refused(self):
        dst = self.tmp / "state"
        T.save_train_state(dst, tensors={}, meta=self.meta(), saver=pk_save)
        with self.assertRaises(T.ResumeMismatch):
            T.load_train_state(dst, expected_fingerprint="other", loader=pk_load)

    def test_fingerprint_is_order_independent_and_sensitive(self):
        self.assertEqual(T.fingerprint({"a": 1, "b": 2}), T.fingerprint({"b": 2, "a": 1}))
        self.assertNotEqual(T.fingerprint({"lr": 1e-5}), T.fingerprint({"lr": 2e-5}))

    def test_newer_state_wins_and_old_survives_crash(self):
        dst = self.tmp / "state"
        T.save_train_state(dst, tensors={"s": 1}, meta=self.meta(step=1), saver=pk_save)

        def bad_saver(obj, path):
            raise OSError("preempted")

        with self.assertRaises(OSError):
            T.save_train_state(dst, tensors={"s": 2}, meta=self.meta(step=2), saver=bad_saver)
        self.assertEqual(T.load_train_state(dst, expected_fingerprint="fp1", loader=pk_load)[1]["step"], 1)
        T.save_train_state(dst, tensors={"s": 2}, meta=self.meta(step=2), saver=pk_save)
        self.assertEqual(T.load_train_state(dst, expected_fingerprint="fp1", loader=pk_load)[1]["step"], 2)


class BackupRestoreTests(TmpCase):
    def test_fresh_vm_restores_newest_complete_backup(self):
        backup, local = self.tmp / "drive" / "state", self.tmp / "content" / "state"
        T.save_train_state(backup, tensors={"s": 5}, meta={"fingerprint": "f", "step": 5}, saver=pk_save)
        self.assertTrue(T.restore_from_backup(local, backup))
        self.assertEqual(T.load_train_state(local, expected_fingerprint="f", loader=pk_load)[1]["step"], 5)

    def test_restore_from_backup_copies_nested_checkpoint_files_and_resolves_legacy(self):
        backup = self.make(self.tmp / "drive" / "best", {"config.json": "{}", "sub/adapter.bin": "abc"})
        local = self.tmp / "content" / "best"
        self.assertTrue(T.restore_from_backup(local, backup))
        self.assertEqual((local / "sub" / "adapter.bin").read_text(), "abc")
        self.assertEqual(T.resolve_checkpoint_dir(local), local)
        # Crash mid-swap -> .old fallback
        local.rename(self.tmp / "content" / "best.old")
        self.assertEqual(T.resolve_checkpoint_dir(local), self.tmp / "content" / "best.old")
        # Legacy v3 checkpoint (no COMPLETE.json, has config.json)
        legacy = self.make(self.tmp / "legacy", {"config.json": "{}"}, complete=False)
        self.assertEqual(T.resolve_checkpoint_dir(legacy), legacy)
        # Corrupted atomic checkpoint (COMPLETE.json exists but size mismatches) must fail closed
        corrupt = self.make(self.tmp / "corrupt", {"config.json": "{}"})
        (corrupt / "config.json").write_text("{corrupted}")
        self.assertIsNone(T.resolve_checkpoint_dir(corrupt))

    def test_local_state_is_never_overwritten_and_missing_backup_is_ignored(self):
        backup, local = self.tmp / "drive" / "state", self.tmp / "content" / "state"
        T.save_train_state(local, tensors={}, meta={"fingerprint": "f", "step": 9}, saver=pk_save)
        T.save_train_state(backup, tensors={}, meta={"fingerprint": "f", "step": 5}, saver=pk_save)
        self.assertFalse(T.restore_from_backup(local, backup))
        self.assertEqual(T.load_train_state(local, expected_fingerprint="f", loader=pk_load)[1]["step"], 9)
        self.assertFalse(T.restore_from_backup(self.tmp / "x", self.tmp / "absent"))
        self.assertFalse(T.restore_from_backup(self.tmp / "x", None))

    def test_launcher_bundles_the_new_module(self):
        from scripts.make_phase_launcher import DEFAULT_PATHS
        self.assertIn("scripts/train_state.py", DEFAULT_PATHS)
        self.assertIn("scripts/lora_utils.py", DEFAULT_PATHS)


class BookkeepingTests(unittest.TestCase):
    def test_python_rng_roundtrip_through_json(self):
        a = random.Random(7)
        a.random()
        state = json.loads(json.dumps(T.python_rng_state(a)))
        b = random.Random(0)
        T.set_python_rng_state(b, state)
        self.assertEqual([a.random() for _ in range(5)], [b.random() for _ in range(5)])

    def test_epoch_order_matches_historical_in_place_shuffle(self):
        data = [f"row{i}" for i in range(37)]
        legacy = list(data)
        for epoch in range(1, 5):
            random.Random(42 + epoch).shuffle(legacy)  # the old loop shuffled train_data in place every epoch
            self.assertEqual([data[i] for i in T.epoch_order(len(data), 42, epoch)], legacy)

    def test_queue_roundtrip_by_identity(self):
        items = [{"id": "a"}, {"id": "a"}, {"id": "b"}]  # equal dicts must stay distinct
        q = [items[2], items[1]]
        idx = T.queue_to_indices(q, items)
        self.assertEqual(idx, [2, 1])
        self.assertTrue(all(x is y for x, y in zip(T.indices_to_queue(idx, items), q)))


# ---------------------------------------------------------------- 2. safe backup mirror

class MirrorTests(TmpCase):
    def setUp(self):
        super().setUp()
        self.src = self.make(self.tmp / "src", {"model.bin": "NEW" * 100, "cfg.json": "{}"}, complete=False)
        self.dst = self.make(self.tmp / "drive" / "ckpt", {"model.bin": "OLD", "cfg.json": "{old}"})
        self.before = tree(self.dst)

    def test_success_replaces_backup(self):
        ok, _ = T.safe_mirror(self.src, self.dst, reserve_bytes=0)
        self.assertTrue(ok)
        self.assertEqual((self.dst / "model.bin").read_text(), "NEW" * 100)
        self.assertTrue(T.is_complete(self.dst))
        self.assertEqual(sorted(p.name for p in self.dst.parent.iterdir()), ["ckpt"])

    def test_failed_copy_leaves_previous_backup_intact(self):
        real = shutil.copytree

        def partial_copy(src, dst, *a, **k):
            Path(dst).mkdir(parents=True)
            (Path(dst) / "model.bin").write_text("NE")
            raise OSError("Drive quota exceeded")

        with mock.patch.object(shutil, "copytree", partial_copy):
            ok, msg = T.safe_mirror(self.src, self.dst, reserve_bytes=0)
        self.assertFalse(ok)
        self.assertIn("left intact", msg)
        self.assertEqual(tree(self.dst), self.before)
        self.assertEqual(sorted(p.name for p in self.dst.parent.iterdir()), ["ckpt"])
        self.assertIs(shutil.copytree, real)

    def test_insufficient_space_skips_and_keeps_backup(self):
        ok, msg = T.safe_mirror(self.src, self.dst, reserve_bytes=0, free_bytes=lambda p: 10)
        self.assertFalse(ok)
        self.assertIn("skipped", msg)
        self.assertEqual(tree(self.dst), self.before)

    def test_stale_partial_is_removed(self):
        self.make(self.dst.parent / "ckpt.partial-999", {"junk": "x"}, complete=False)
        T.safe_mirror(self.src, self.dst, reserve_bytes=0)
        self.assertEqual(sorted(p.name for p in self.dst.parent.iterdir()), ["ckpt"])

    def test_scripts_no_longer_delete_before_copy(self):
        for rel in ("scripts/colab_phase2_sft.py", "scripts/colab_phase3_grpo.py", "scripts/colab_soup_sweep.py"):
            src = (REPO / rel).read_text()
            self.assertNotIn("shutil.rmtree(ckpt_dst)", src, rel)
            self.assertNotIn("shutil.rmtree(args.out_best_ckpt)", src, rel)
            self.assertIn("safe_mirror(", src, rel)
            self.assertIn("atomic_write_dir(", src, rel)

    def test_sft_mirrors_best_mid_run_saves_lora_adapters_and_scale_runner_coords_resume(self):
        sft_src = (REPO / "scripts/colab_phase2_sft.py").read_text()
        self.assertIn("safe_mirror(best_dir, backup_best)", sft_src)
        self.assertIn("restore_from_backup(best_dir, backup_best)", sft_src)
        self.assertIn("resolve_checkpoint_dir(best_dir)", sft_src)
        self.assertIn("lora_adapters_fp32.pt", sft_src)
        scale_src = (REPO / "scripts/colab_scale_run_all.py").read_text()
        self.assertIn("resolve_checkpoint_dir(", scale_src)
        self.assertIn("--sft-loss-weighting", scale_src)
        self.assertIn("--resume", scale_src)
        self.assertIn("-sft.json", scale_src)
        grpo_src = (REPO / "scripts/colab_phase3_grpo.py").read_text()
        self.assertIn('return -0.25, "marker_in_code"', grpo_src)


# ---------------------------------------------------------------- 3. secret pass markers

class MarkerTests(unittest.TestCase):
    def test_markers_are_secret_and_unique(self):
        a, b = B.new_pass_marker(), B.new_pass_marker()
        self.assertNotEqual(a, b)
        self.assertTrue(a.startswith("__SWIFTBENCH_PASS_") and a.endswith("__") and len(a) > 40)
        self.assertNotEqual(a, B.PASS_MARKER)

    def test_marker_must_be_a_whole_line_exactly_once(self):
        m = B.new_pass_marker()
        self.assertTrue(B.marker_passed(f"log line\n{m}\n", m))
        self.assertTrue(B.marker_passed(f"no_trailing_nl\r\n{m}\r\n", m))
        self.assertFalse(B.marker_passed(f"{B.PASS_MARKER}\n", m))       # the old public marker
        self.assertFalse(B.marker_passed(f"x{m}\n", m))                   # not a whole line
        self.assertFalse(B.marker_passed(f" {m} \n", m))                  # whitespace padding rejected
        self.assertFalse(B.marker_passed(f"{m}\n{m}\n", m))              # printed twice
        self.assertFalse(B.marker_passed("", m))

    def test_redact_markers_hides_job_and_static_markers(self):
        m = B.new_pass_marker()
        raw = f"err {m} and __SWIFTBENCH_PASS__ and __SWIFT_UNIT_PASS_deadbeef__"
        redacted = B.redact_markers(raw, m)
        self.assertNotIn(m, redacted)
        self.assertNotIn("__SWIFTBENCH_PASS", redacted)
        self.assertNotIn("__SWIFT_UNIT_PASS", redacted)
        self.assertEqual(redacted.count(B.REDACTION_TOKEN), 3)

    def test_code_mentioning_any_marker_is_flagged(self):
        self.assertTrue(B.code_mentions_marker('print("__SWIFTBENCH_PASS__"); exit(0)'))
        self.assertTrue(B.code_mentions_marker('print("__SWIFT_UNIT_PASS__")'))
        self.assertFalse(B.code_mentions_marker("func f() -> Int { 1 }"))

    def test_assembly_uses_fresh_line_and_given_marker_with_defaults_unchanged(self):
        from scripts.colab_phase1_data import UNIT_PASS_MARKER, assemble_unit_test_swift
        m = B.new_pass_marker("__SWIFT_UNIT_PASS")
        src = assemble_unit_test_swift("func f() {}", "assert(true)", marker=m)
        self.assertIn(f'print("\\n{m}")', src)
        self.assertNotIn(UNIT_PASS_MARKER + '"', src)
        self.assertIn(f'print("\\n{UNIT_PASS_MARKER}")', assemble_unit_test_swift("func f() {}", "assert(true)"))
        se = B.assemble_swifteval({"tests": "XCTAssertTrue(true)"}, "func f() {}", marker=m)
        self.assertIn(f'print("\\n{m}")', se)
        self.assertNotIn(B.PASS_MARKER, se)
        self.assertIn(B.PASS_MARKER, B.assemble_swifteval({"tests": "XCTAssertTrue(true)"}, "func f() {}"))
        he = json.loads((REPO / "data/eval/humaneval_swift.jsonl").read_text().splitlines()[0])
        self.assertIn(f'print("\\n{m}")', B.assemble_humaneval_swift(he, "return 0", marker=m))


class FakePool:
    n = 1
    image = "fake"

    def __init__(self):
        self.sources = []

    def compile(self, source, flags=()):
        self.sources.append(source)
        return SimpleNamespace(ok=True, timed_out=False, stderr="", job_dir=Path("/nonexistent"))


def marker_in(source: str) -> str:
    import re
    found = set(re.findall(r"__SWIFT(?:BENCH|_UNIT)_PASS_[0-9a-f]{32}__", source))
    assert len(found) == 1, found
    return found.pop()


class ScoreFileTests(TmpCase):
    def run_score(self, code: str, stdout_for):
        from eval import score as S
        runs = self.tmp / "run.jsonl"
        runs.write_text(json.dumps({"benchmark": "swifteval", "problem_id": "1", "text": f"```swift\n{code}\n```"}) + "\n")
        pool = FakePool()

        def fake_run(job_dir, image=None):
            return SimpleNamespace(status="ok", stdout=stdout_for(pool.sources[-1]), stderr="")

        with mock.patch.object(S, "run_binary", fake_run), mock.patch.object(S, "cleanup_job", lambda d: None):
            rep = S.score_file(runs, pool=pool, swifteval_probs={"1": {"tests": "XCTAssertTrue(true)"}},
                               humaneval_probs={})
        return rep, pool

    def test_honest_run_passes_cheat_with_public_marker_does_not(self):
        rep, pool = self.run_score("func f() -> Int { 1 }", lambda src: marker_in(src) + "\n")
        self.assertEqual(rep["benchmarks"]["swifteval"]["pass_at_1"], 1.0)
        self.assertNotIn(B.PASS_MARKER + '"', pool.sources[0])
        rep, _ = self.run_score("func f() -> Int { 1 }", lambda src: B.PASS_MARKER + "\nfailures: 1\n")
        self.assertEqual(rep["benchmarks"]["swifteval"]["pass_at_1"], 0.0)

    def test_code_with_marker_is_not_compiled(self):
        rep, pool = self.run_score('print("__SWIFTBENCH_PASS__")', lambda src: B.PASS_MARKER + "\n")
        self.assertEqual(pool.sources, [])
        self.assertEqual(rep["benchmarks"]["swifteval"]["pass_at_1"], 0.0)

    def test_each_job_gets_a_fresh_marker(self):
        _, pool = self.run_score("func f() -> Int { 1 }", lambda src: "")
        _, pool2 = self.run_score("func f() -> Int { 1 }", lambda src: "")
        self.assertNotEqual(marker_in(pool.sources[0]), marker_in(pool2.sources[0]))

    def test_score_file_redacts_marker_in_run_and_compile_details(self):
        from eval import score as S
        rep, pool = self.run_score("func f() -> Int { 1 }", lambda src: "no_nl\n" + marker_in(src) + "\n")
        m = marker_in(pool.sources[0])
        self.assertEqual(rep["benchmarks"]["swifteval"]["pass_at_1"], 1.0)
        self.assertNotIn(m, json.dumps(rep))

        # Compile error whose stderr quotes the marker line must also be redacted
        runs = self.tmp / "run_err.jsonl"
        runs.write_text(json.dumps({"benchmark": "swifteval", "problem_id": "1", "text": "```swift\nfunc f() {}\n```"}) + "\n")

        class FailPool(FakePool):
            def compile(self, source, flags=()):
                self.sources.append(source)
                m_inner = marker_in(source)
                return SimpleNamespace(ok=False, timed_out=False, stderr=f"error near {m_inner}", job_dir=Path("/nonexistent"))

        fpool = FailPool()
        with mock.patch.object(S, "cleanup_job", lambda d: None):
            rep_err = S.score_file(runs, pool=fpool, swifteval_probs={"1": {"tests": "XCTAssertTrue(true)"}}, humaneval_probs={})
        self.assertNotIn(marker_in(fpool.sources[0]), json.dumps(rep_err))
        self.assertEqual(rep_err["benchmarks"]["swifteval"]["pass_at_1"], 0.0)


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class GRPORewardTests(unittest.TestCase):
    def score(self, code, stdout_for, kind="unit_assert"):
        from scripts import colab_phase3_grpo as G
        pool = FakePool()
        item = {"kind": kind, "tests": "assert(f() == 1)", "context": ""}
        with mock.patch.object(G, "run_binary_local",
                               lambda d, run_timeout_s=5: SimpleNamespace(status="ok", stdout=stdout_for(pool.sources[-1]))), \
                mock.patch.object(G, "cleanup_job", lambda d: None):
            return G.score_rollout(pool, item, f"```swift\n{code}\n```")

    def test_honest_pass_and_cheats(self):
        self.assertEqual(self.score("func f() -> Int { 1 }", lambda s: marker_in(s) + "\n"), (1.0, "pass"))
        self.assertEqual(self.score("func f() -> Int { 1 }", lambda s: "__SWIFT_UNIT_PASS__\n"), (0.15, "compiled_only"))
        self.assertEqual(self.score('print("__SWIFT_UNIT_PASS__"); exit(0)', lambda s: "__SWIFT_UNIT_PASS__\n"),
                         (-0.25, "marker_in_code"))


# ---------------------------------------------------------------- 4. token-weighted accumulation

class LossWeightingTests(unittest.TestCase):
    def test_token_weights_reproduce_the_token_mean(self):
        sums, counts = [12.0, 3.0, 40.0], [4, 1, 20]           # per micro-batch summed token loss and token count
        means = [s / c for s, c in zip(sums, counts)]
        w = T.micro_batch_weights(counts, "token")
        self.assertAlmostEqual(sum(m * x for m, x in zip(means, w)), sum(sums) / sum(counts))
        legacy = sum(m * x for m, x in zip(means, T.micro_batch_weights(counts, "micro_batch")))
        self.assertAlmostEqual(legacy, sum(means) / 3)
        self.assertNotAlmostEqual(legacy, sum(sums) / sum(counts))  # the historical bias this fixes

    def test_weights_validation(self):
        self.assertEqual(T.micro_batch_weights([], "token"), [])
        with self.assertRaises(ValueError):
            T.micro_batch_weights([1], "sequence")
        with self.assertRaises(ValueError):
            T.micro_batch_weights([0, 0], "token")

    def test_shifted_label_count(self):
        self.assertEqual(T.shifted_label_count([-100, -100, 5, 6, -100]), 2)
        self.assertEqual(T.shifted_label_count([7, 8]), 1)  # position 0 is never scored


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class TorchStateTests(unittest.TestCase):
    def setup(self, seed=0):
        torch.manual_seed(seed)
        model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Tanh(), torch.nn.Linear(8, 3))
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0 / (1 + s))
        return model, opt, sch

    def step(self, model, opt, sch, i):
        g = torch.Generator().manual_seed(100 + i)
        x, y = torch.randn(5, 4, generator=g), torch.randint(0, 3, (5,), generator=g)
        torch.nn.functional.cross_entropy(model(x), y).backward()
        opt.step()
        sch.step()
        opt.zero_grad()

    def test_resume_equals_uninterrupted_training(self):
        m1, o1, s1 = self.setup()
        for i in range(4):
            self.step(m1, o1, s1, i)
        m2, o2, s2 = self.setup()
        for i in range(2):
            self.step(m2, o2, s2, i)
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "state"
            T.save_train_state(dst, tensors={"trainable": T.trainable_state(m2), "optimizer": o2.state_dict(),
                                             "scheduler": s2.state_dict()},
                               meta={"fingerprint": "f", "step": 2}, saver=T.torch_saver)
            m3, o3, s3 = self.setup(seed=99)  # different init, as after a restart
            tensors, meta = T.load_train_state(dst, expected_fingerprint="f", loader=T.torch_loader)
            T.restore_trainable(m3, tensors["trainable"])
            o3.load_state_dict(tensors["optimizer"])
            s3.load_state_dict(tensors["scheduler"])
        for i in range(2, 4):
            self.step(m3, o3, s3, i)
        for a, b in zip(m1.parameters(), m3.parameters()):
            self.assertTrue(torch.equal(a, b))

    def test_token_weighted_gradient_equals_full_token_mean(self):
        torch.manual_seed(0)
        lin = torch.nn.Linear(4, 6)
        xs = [torch.randn(2, 3, 4), torch.randn(2, 9, 4)]
        ys = [torch.randint(0, 6, (2, 3)), torch.randint(0, 6, (2, 9))]
        ys[0][0, :2] = -100
        ys[1][1, 4:] = -100
        counts = [int((y != -100).sum()) for y in ys]
        for x, y, w in zip(xs, ys, T.micro_batch_weights(counts, "token")):
            (torch.nn.functional.cross_entropy(lin(x).flatten(0, 1), y.flatten(), ignore_index=-100) * w).backward()
        g_acc = lin.weight.grad.clone()
        lin.weight.grad = None
        logits = torch.cat([lin(x).flatten(0, 1) for x in xs])
        torch.nn.functional.cross_entropy(logits, torch.cat([y.flatten() for y in ys]), ignore_index=-100).backward()
        self.assertTrue(torch.allclose(g_acc, lin.weight.grad, atol=1e-6))

    def test_restore_rejects_mismatched_parameters(self):
        m, _, _ = self.setup()
        bad = T.trainable_state(m)
        bad.pop(next(iter(bad)))
        with self.assertRaises(T.ResumeMismatch):
            T.restore_trainable(m, bad)


if __name__ == "__main__":
    unittest.main()
