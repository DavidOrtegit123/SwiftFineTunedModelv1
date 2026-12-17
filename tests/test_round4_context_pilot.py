import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from data_gen import round4_context_pilot as p
from data_gen import round4_context_checks as c
from tests.private_data import requires_private

FIXTURE = dict(task="Check the fixture.", context="struct Probe { let n: Int }",
               signature="func checkProbe(_ p: Probe) -> Bool")


class PilotTests(unittest.TestCase):
    def test_ownership(self):
        self.assertEqual(c.contract(FIXTURE)["supplied"], ["Probe"])
        for change in [dict(task="Define struct Probe."), dict(signature="public "+FIXTURE["signature"]),
                       dict(context="enum Probe: Error { case broken }"),
                       dict(context=FIXTURE["context"]+"\n"+FIXTURE["signature"]+" {}")]:
            with self.assertRaises(c.Reject):
                c.contract(FIXTURE | change)

    def test_no_spawn(self):
        for expr in ("Task { }", "Task.detached { }", "async let x = y()", "Task<Void,Never> {}",
                     "DispatchQueue.main.async {}", "Task . detached {}"):
            self.assertRegex(expr, c.FORBIDDEN)
        self.assertNotRegex("await Task.yield()", c.FORBIDDEN)

    def test_blind(self):
        spec = c.contract(FIXTURE | dict(body="HIDDEN", cases=["PRIVATE"]))
        text = json.dumps(p.messages(0,spec))
        self.assertNotIn("HIDDEN",text)
        self.assertNotIn("PRIVATE",text)
        self.assertNotIn(p.OBJECTIVES[0],text)

    def test_stops(self):
        rows = [dict(p.slot(i),status="rejected") for i in range(12)]
        self.assertEqual(p.stop(rows[:8]),"zero_gain")
        rows[0]["status"]="duplicate"
        self.assertEqual(p.stop(rows[:4]),"duplicate_limit")
        rows[0]["status"]="review"
        for r in rows[:6]:
            r.update(pair=[],accepted=True)
        self.assertEqual(p.stop(rows[:6]),"review_limit")
        for r in rows[:5]:
            r.update(accepted=False)
        self.assertEqual(p.stop(rows[:5]),"unreachable")
        rows[0]["status"]="budget"
        self.assertEqual(p.stop(rows[:1]),"budget")

    def test_sticky_before_client(self):
        for f in ("STOP","active","calls.jsonl"):
            with tempfile.TemporaryDirectory() as d, patch.object(p,"OUT",Path(d)), patch.object(p.api,"DeepSeekClient") as client:
                (p.OUT/f).touch()
                with self.assertRaises(RuntimeError):
                    p.launch(1)
                client.assert_not_called()

    def test_budget(self):
        client=Mock()
        client.usage.usd_spent=0.0499
        with self.assertRaises(p.Exhausted):
            p.ask(client,p.slot(0),0)
        client.chat.assert_not_called()

    def test_journal(self):
        rows,logs=[],[]
        for i in range(8):
            row=p.slot(i)
            prompt=p.messages(i)
            usage=dict(cache_hit_tokens=0,cache_miss_tokens=12,completion_tokens=4,prompt_tokens=12,
                       cost_usd=p.api.estimate_cost_usd(p.MODEL,0,12,4,is_off_peak=False))
            logs.append(dict(usage,seed_id=row["id"],root_id=row["id"],role="author",attempt=1,
                             status="ok",model=p.MODEL,is_off_peak=False))
            row.update(status="rejected",calls=[dict(prompt_sha=p.digest(prompt),output_sha=p.digest("x"),
                       reply="x",version=p.VERSION,usage=usage,reserve=0.003)])
            rows.append(row)
        ledger=dict(calls=8,max_budget_usd=p.CAP,cache_hit_tokens=0,cache_miss_tokens=96,
                    completion_tokens=32,usd_spent_exact=8*usage["cost_usd"])
        p.reconcile(rows,logs,ledger)
        for bad in [rows[::-1],rows[4:]+rows[:4],rows[:7]+rows[:1],rows[:-1]]:
            with self.assertRaises(RuntimeError):
                p.reconcile(bad,logs,ledger)
        with self.assertRaises(RuntimeError):
            p.reconcile(rows,logs,ledger | dict(usd_spent_exact=0))
        rows[0]["pair"] = c.views(rows[1]["id"], c.contract(FIXTURE),"fixture","fixture")
        with self.assertRaisesRegex(RuntimeError,"pair"):
            p.reconcile(rows,logs,ledger)

    @requires_private("data/synth/round4/batch9/r4_batch9_stop.json")
    def test_offline_two_waves(self):
        reply = dict(choices=[dict(message=dict(content="{}"))],
                     usage=dict(prompt_tokens=25,completion_tokens=2,
                                prompt_cache_hit_tokens=0,prompt_cache_miss_tokens=25))
        with (tempfile.TemporaryDirectory() as d, patch.object(p,"OUT",Path(d)),
              patch.object(c.builder,"load_tokenizer"), patch.object(c,"history"),
              patch.object(c,"CompilePool"), patch.object(p.api,"load_api_key",return_value="fixture"),
              patch.object(p.api.urllib.request,"urlopen") as request,
              patch.object(p.api,"is_off_peak_utc",return_value=(False,"peak"))):
            request.return_value.__enter__.return_value.read.return_value=json.dumps(reply).encode()
            p.launch(1)
            with self.assertRaises(FileNotFoundError):
                p.launch(2)
            p.review(1,{})
            p.launch(2)
            p.review(2,{})
            self.assertEqual(p.read(p.OUT/"STOP"),"zero_gain")
            with self.assertRaises(RuntimeError):
                p.launch(3)
            self.assertEqual(request.call_count,8)

    def test_explicit_internal_generic_and_scoped_assert(self):
        sig = "internal func checkProbe<T: Sendable>(_ p: Probe, _ t: T) -> Bool"
        self.assertEqual(c.contract(FIXTURE | dict(signature=sig))["name"], "checkProbe")
        self.assertEqual(c.case_code("do {\n assert(observed)\n}"), "assert(observed)")
        self.assertNotEqual(c.case_code("do {}\ndo { assert(observed) }"), "assert(observed)")
