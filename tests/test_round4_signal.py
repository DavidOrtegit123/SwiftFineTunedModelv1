import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from scripts import round4_signal as p


class SignalTest(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch"), "trainer uses torch")
    def test_parity(self):
        from scripts import colab_phase3_grpo as trainer
        pool = object.__new__(p.sandbox.CompilePool)
        pool.image = p.IMAGE
        row = dict(kind="unit_assert", tests="fixture", context="struct Existing {}")
        marker = p.new_pass_marker()
        with patch.object(p, "new_pass_marker", return_value=marker), \
             patch.object(trainer, "new_pass_marker", return_value=marker), \
             patch.object(p.sandbox, "cleanup_job"), patch.object(trainer, "cleanup_job"), \
             patch.object(trainer, "run_binary_local") as local, patch.object(p.sandbox, "run_binary") as run, \
             patch.object(pool, "compile") as compile_mock:
            for text, ok, status, stdout in [
                    ("", True, "ok", ""), ("struct Existing {}", True, "ok", ""),
                    (marker, True, "ok", ""), ("raw", False, "", ""), ("```swift\nraw\n```", False, "", ""),
                    ("raw", True, "timeout", ""), ("raw", True, "nonzero", marker),
                    ("raw", True, "ok", marker), ("raw", True, "ok", marker+"\n"+marker)]:
                compile_mock.return_value = SimpleNamespace(ok=ok, job_dir=None, timed_out=False, stderr="error:", swift_error=True)
                run.return_value = local.return_value = SimpleNamespace(status=status, stdout=stdout)
                compile_mock.reset_mock()
                expected = trainer.score_rollout(pool, row, text)
                calls = compile_mock.call_args_list[:]
                compile_mock.reset_mock()
                local.reset_mock()
                self.assertEqual(p.score(pool, row, text)[:2], expected)
                self.assertEqual(compile_mock.call_args_list, calls)
                local.assert_not_called()
            run.return_value = SimpleNamespace(status="error")
            with self.assertRaises(RuntimeError):
                p.score(pool, row, "raw")

    def test_long_diagnostic_and_docker_failure(self):
        pool = object.__new__(p.sandbox.CompilePool)
        pool.image = p.IMAGE
        import queue
        pool._free = queue.Queue()
        pool._free.put("fixture")
        pool.timeout_s = 60
        with patch.object(pool, "new_job", return_value=p.Path("mock")), \
             patch.object(p.sandbox, "cleanup_job"), patch.object(p.subprocess, "run") as run:
            run.return_value = SimpleNamespace(returncode=1, stderr="main.swift:2: error: " + "x"*8100)
            self.assertEqual(p.score(pool, {"tests":"fixture"}, "raw")[-1], "truncated_diagnostic")
            run.return_value = SimpleNamespace(returncode=137, stderr="")
            self.assertEqual(p.score(pool, {"tests":"fixture"}, "raw")[-1], "compile_timeout")
            run.return_value = SimpleNamespace(returncode=1, stderr="docker error: worker unavailable")
            with self.assertRaises(RuntimeError):
                p.score(pool, {"tests":"fixture"}, "raw")

    def test_wrong_backend(self):
        with self.assertRaises(RuntimeError):
            p.score(None, {}, "")

    def test_readout(self):
        def group(seq):
            return dict(track="algo_unit", samples=[
                dict(text=str(i), reward=r, status={1:"pass", .15:"compiled_only"}.get(r, "compile_error"),
                     finish="eos", execution="ok") for i, r in enumerate(seq * 4)])
        groups = [group(s) for s in [[1,.15], [0,.15], [0,-.05], [0,0], [1,1]]] * 4
        c = p.summarize(groups)["algo_unit"]
        self.assertEqual(c["active"], 12)
        for key in ["mixed_pass","pass_and_compiled_failure","mixed_compile","constant","penalties","all_pass"]:
            self.assertEqual(c[key], 4)
        with self.assertRaises(RuntimeError):
            p.summarize(groups[:-1])
