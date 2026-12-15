import json
import unittest
from unittest.mock import patch

from data_gen import round4_context_preflight as p
from data_gen.round4_context_checks import Reject, ROOT

ARCHIVE = ROOT / "context_flash_1214"


def event(i, author=None):
    prompt = p.messages(i, author)
    reserve = p.api.estimate_worst_case_request_cost_usd(p.MODEL, prompt, p.LIMITS[int(author is not None)])
    usage = dict(prompt_tokens=10, prompt_cache_hit_tokens=0, prompt_cache_miss_tokens=10,
                 completion_tokens=5)
    return dict(slot=i, role="author" if author is None else "blind", prompt=prompt, reserve=reserve,
                usage=usage, cost=p.api.estimate_cost_usd(p.MODEL, 0, 10, 5, is_off_peak=True),
                off_peak=True, reply="{}", outcome="rejected")


class MockPreflight(unittest.TestCase):
    def test_schema(self):
        for raw in ('{"body":"x","body":"y"}', '[]', 'null', '{}', 'invalid'):
            with self.assertRaises(Reject):
                p.validate(raw)
        with self.assertRaisesRegex(Reject, "ambiguous"):
            p.validate('{"ambiguous":true}', {})
        for i in range(12):
            content = p.messages(i)[1]["content"]
            for key in p.FIELDS:
                self.assertIn("\n"+key+": ", content)
            self.assertIn(p.OBJECTIVES[i], content)
        self.assertEqual(len(set(p.OBJECTIVES)), 12)

    def test_blind_scope(self):
        fields = dict.fromkeys(p.CONTRACT, "allowed")
        fields.update(body="hidden", cases=["secret"], wrong="controlXYZ")
        content = p.messages(0, fields)[1]["content"]
        for token in ("hidden", "secret", "controlXYZ", p.OBJECTIVES[0]):
            self.assertNotIn(token, content)

    def test_journal(self):
        events = [event(i) for i in range(8)]
        with patch.object(p.api, "DeepSeekClient") as client:
            self.assertEqual(p.mock_journal(events, cap=1)["stop"], "zero_gain")
            for bad in (events[::-1], events[4:]+events[:4], events[:4]*2, events[:3], events+[event(8)]):
                with self.assertRaises(Reject):
                    p.mock_journal(bad, cap=1)
            for kw in (dict(cap=0), dict(cap=1, stopped=True), dict(cap=1, namespace=ARCHIVE.name)):
                with self.assertRaises(Reject):
                    p.mock_journal(events, **kw)
            client.assert_not_called()

    def test_binding(self):
        events = [event(i) for i in range(4)]
        for change in (dict(role="blind"), dict(off_peak=False), dict(prompt=[]), dict(reserve=0),
                       dict(cost=0), dict(outcome="pass")):
            with self.assertRaises(Reject):
                p.mock_journal([events[0] | change]+events[1:], cap=1)

    def test_cross_checks_and_stops(self):
        # Only simulate shape here. No teacher text or Swift fixtures required.
        author = dict.fromkeys(p.CONTRACT, "mock")
        def passing(i, contract=None):
            return event(i, contract) | dict(outcome="pass", wrong="assertion", stub="trap",
                                             runs=[True]*(6 if contract else 2), accepted=True)
        with patch.object(p, "validate", return_value=author):
            events = [passing(i, a) for i in range(3) for a in (None, author)]
            self.assertEqual(p.mock_journal(events, cap=1)["stop"], "target")
            for change in (dict(wrong="overflow"), dict(stub="ok"), dict(runs=[True]*5)):
                with self.assertRaises(Reject):
                    p.mock_journal(events[:-1]+[events[-1] | change], cap=1)
            with self.assertRaisesRegex(Reject, "interrupted"):
                p.mock_journal(events[:1], cap=1)
            dup = [event(0) | dict(outcome="duplicate")] + [event(i) for i in range(1, 4)]
            self.assertEqual(p.mock_journal(dup, cap=1)["stop"], "duplicate_limit")

    @unittest.skipUnless((ARCHIVE/"sha256.json").exists(), "local pilot archive")
    def test_pinned_archive(self):
        findings = p.replay()
        self.assertEqual(list(findings), list(range(1, 9)))
        for i, term in enumerate(("thin context", "scoped", "Docker failure", "supplied API",
                                  "missing", "nonfinite", "duplicate", "scheduler"), 1):
            self.assertIn(term, findings[i])
        self.assertIn("body", findings[4])
        raw = json.loads((ARCHIVE/"ctx1214_02_author_receipt.json").read_text())["reply"]
        author = p.validate(raw)
        for change in (dict(extra=True), dict(body=" "), dict(cases=author["cases"][:2]),
                       dict(cases=author["cases"]+["extra"]), dict(wrong=author["body"])):
            with self.assertRaises(Reject):
                p.validate(json.dumps(author | change))
        with self.assertRaisesRegex(Reject, "identical suite"):
            p.validate(json.dumps(dict(body=author["body"], cases=author["cases"][::-1])), author)
