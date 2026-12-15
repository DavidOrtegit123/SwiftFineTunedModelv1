import json
import unittest
from unittest.mock import Mock, patch

from data_gen import round4_context_launcher as launch
from data_gen import round4_context_checks as c
from tests.test_round4_context_preflight import event, ARCHIVE


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.options = dict(simulated_cap=1, reviews={}, pool=Mock(spec=c.CompilePool, image=c.IMAGE),
                            index=Mock(), tokenizer=Mock())
        for obj, name, value in [(launch, "preflight", {}), (launch, "archived_replies", set()),
                                 (launch.schema.api, "DeepSeekClient", None)]:
            m = patch.object(obj, name, return_value=value)
            mock = m.start()
            self.addCleanup(m.stop)
            if name == "DeepSeekClient":
                self.addCleanup(mock.assert_not_called)

    def test_cli_fails_before_docker(self):
        with patch.object(c, "CompilePool") as pool, patch.object(c.builder, "load_tokenizer") as tok:
            launch.main([])
            with self.assertRaises(json.JSONDecodeError):
                launch.main(["--docker-replay", "pyproject.toml"])  # not JSON
            tok.assert_not_called()
            pool.assert_not_called()

    def test_no_host_pool(self):
        self.options["pool"] = Mock(image=c.IMAGE)
        with self.assertRaisesRegex(c.Reject, "sandbox image"):
            launch.replay([], **self.options)

    def test_terminal_and_accounting(self):
        events = [event(i) for i in range(8)]
        result = launch.replay(events, **self.options)
        self.assertEqual(result["stop"], "zero_gain")
        self.assertEqual(result["calls"], 8)
        for bad in (events[:1], events[::-1], events+[event(8)],
                    [events[0] | dict(cost=0)]+events[1:]):
            with self.assertRaises(c.Reject):
                launch.replay(bad, **self.options)
        with self.assertRaisesRegex(c.Reject, "reservation"):
            launch.replay(events, **(self.options | dict(simulated_cap=0)))

    def test_duplicate_boundary(self):
        launch.archived_replies.return_value = {launch.digest("old")}
        events = [event(0) | dict(reply="old")]+[event(i) for i in range(1, 4)]
        self.assertEqual(launch.replay(events, **self.options)["stop"], "duplicate_limit")

    def test_order_and_review_binding(self):
        # Opaque mock payloads. No teacher text or training implementation.
        a = dict.fromkeys(launch.schema.CONTRACT, "contract")
        a.update(cases=["a"]*3, wrong="control", body="author")
        b = dict(cases=["b"]*4, body="blind")
        events = [event(0) | dict(reply="A"), event(0, a) | dict(reply="B")]
        events.extend(event(i) for i in range(1, 4))
        def parse(raw, author):
            if raw == "{}":
                raise c.Reject("invalid")
            return a if author is None else b
        with (patch.object(launch.schema, "validate", side_effect=parse),
              patch.object(c, "contract", return_value=a),
              patch.object(c, "materialize", side_effect=lambda _, x: (x["body"], "tests", [])),
              patch.object(c, "views", side_effect=lambda *args: [{}, {}]),
              patch.object(c, "screen_pair") as screen, patch.object(c, "run_cases") as run):
            with self.assertRaisesRegex(c.Reject, "missing review"):
                launch.replay(events, **self.options)
            self.assertEqual(run.call_count, 3)
            run.reset_mock()
            screen.reset_mock()
            for replies in ("A", "AB"):
                key = launch.digest([launch.NAMESPACE+"_01", *map(launch.digest, replies)])
                self.options["reviews"][key] = True
            result = launch.replay(events, **self.options)
            self.assertEqual(result["rows"][0]["counts"], [3, 4])
            self.assertEqual(screen.call_count, 2)
            self.assertEqual([(call.args[2], call.args[3][0]) for call in run.call_args_list
                              if not call.kwargs], [("author", "a"), ("blind", "b"),
                                                    ("author", "b"), ("blind", "a")])
            self.assertEqual([call.kwargs["control"] for call in run.call_args_list if call.kwargs],
                             ["stub", "wrong"]*2)
            run.side_effect = c.Reject("trap")
            with self.assertRaisesRegex(c.Reject, "journal order"):
                launch.replay(events, **self.options)


@unittest.skipUnless((ARCHIVE/"sha256.json").exists(), "local archive")
class ArchiveTests(unittest.TestCase):
    def test_pinned_preflight(self):
        self.assertFalse(launch.preflight()["dispatch"])
        raw = json.loads((ARCHIVE/"ctx1214_02_author_receipt.json").read_text())["reply"]
        self.assertIn(launch.digest(raw), launch.archived_replies())
        with patch.object(launch, "NAMESPACE", ARCHIVE.name), self.assertRaises(c.Reject):
            launch.preflight()
