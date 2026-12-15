"""Sandbox engineering fixtures only. No candidate data or teacher calls."""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from data_gen import round4_context_checks as c

CONTEXT = """
actor Recorder {
    var history: [Int] = []
    func record(_ value: Int) -> [Int] {
        history.append(value)
        return history
    }
}
@MainActor final class Counter {
    var n = 0
    func increment() { n += 1 }
}
"""
CASES = [
    """let recorder = Recorder()
let first = await recorder.record(7)
let second = await recorder.record(2)
assert(first == [7] && second == [7, 2])""",
    """let counter = await Counter()
await counter.increment()
let observed = await counter.n
assert(observed == 1)""",
    """do {
    let recorder = Recorder()
    let trace = await recorder.record(3)
    assert(trace == [3])
}""",
]


@unittest.skipUnless(os.getenv("R4_DOCKER_TESTS") == "1", "opt-in Docker")
class SandboxControls(unittest.TestCase):
    def test_concurrency_and_controls(self):
        with c.CompilePool(1, image=c.IMAGE) as pool:
            c.run_cases(pool, CONTEXT, "", CASES)
            c.run_cases(pool, CONTEXT, "", CASES[:2]+[CASES[2].replace("[3]", "[4]")],
                        control="wrong")
            c.run_cases(pool, "", "func stubProbe() -> Int", ["assert(stubProbe() == 0)"],
                        control="stub")
            with self.assertRaisesRegex(c.Reject, "unexpected trap"):
                c.run_cases(pool, "", "", ["assert(false)", "let n = Int.max\nassert(n+1 == 0)"],
                            control="wrong")
            with self.assertRaisesRegex(c.Reject, "weak control"):
                c.run_cases(pool, "", "", ["assert(true)"], control="wrong")


class ControlTests(unittest.TestCase):
    def run_control(self, runs, kind="wrong"):
        pool = Mock(image=c.IMAGE)
        pool.compile.return_value = SimpleNamespace(ok=True, timed_out=False, job_dir="job", stderr="")
        with (patch.object(c.secrets, "token_hex", return_value="secret"),
              patch.object(c, "new_pass_marker", return_value="done"),
              patch.object(c, "cleanup_job") as cleanup,
              patch.object(c, "run_binary", side_effect=runs)):
            try:
                c.run_cases(pool, "", "", ["assert(false)"], control=kind)
            finally:
                cleanup.assert_called_once_with("job")

    def test_control_evidence(self):
        valid = SimpleNamespace(status="ok", stdout="secret:false\nsecret\n\ndone\n")
        self.run_control([valid, valid])
        for output in ("", "secret:false\n", "secret:false\nsecret\n\nother\n",
                       "secret:true\nsecret\n\ndone\n", "other:false\nsecret\n\ndone\n"):
            with self.assertRaises(c.Reject):
                self.run_control([valid, SimpleNamespace(status="ok", stdout=output)])

    def test_crash_is_not_a_control(self):
        for mode in ("stub", "wrong"):
            with self.assertRaises(c.Reject):
                self.run_control([SimpleNamespace(status="nonzero", stdout="", stderr="overflow")], mode)
            for status in ("killed", "error", "timeout", "output_truncated"):
                with self.assertRaises(RuntimeError):
                    self.run_control([SimpleNamespace(status=status)], mode)

    def test_instrument_only_case_assertion(self):
        case = 'do {\nlet s = "assert(false)"\nassert(!s.isEmpty)\n}'
        self.assertIn('let s = "assert(false)"\nrecord_id(!s.isEmpty)', c.instrument(case, "id"))
        for case in ("assert(true)\nassert(false)", "fatalError()", "Swift.assert(true)"):
            with self.assertRaises(c.Reject):
                c.instrument(case, "id")
