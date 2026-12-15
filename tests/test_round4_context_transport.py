"""Offline tests for the single-attempt transport adapter. Fake exchange and clock only.

Reuses the coordinator suite's base, fixtures, opaque payloads and crash hooks. No network,
credentials, client construction, Swift execution or training solutions.
"""
import ast
import datetime as dt
import json
import unittest
from pathlib import Path
from unittest.mock import Mock

from data_gen import round4_context_transport as tr
from tests.test_round4_context_coordinator import (COST, SAT, VERSION, Base, Clock, Crash, binding,
                                                   co, crash_at, kinds, records)

UTC = dt.timezone.utc
USAGE = dict(prompt_tokens=10, prompt_cache_hit_tokens=0, prompt_cache_miss_tokens=10,
             completion_tokens=5, total_tokens=15)
PROVIDER_ID = "cmpl-provider-0001"
RID = "sim_ctx_01_author"


def envelope(content, **over):
    body = dict(id=PROVIDER_ID, object="chat.completion", model=VERSION,
                choices=[dict(index=0, message=dict(role="assistant", content=content),
                              finish_reason="stop")], usage=dict(USAGE))
    body.update(over)
    return body


def ok(content, **over):
    return tr.Exchanged(200, json.dumps(envelope(content, **over)).encode())


def message(**change):
    return ok("x", choices=[dict(index=0, message=dict(dict(role="assistant", content="x"), **change),
                                 finish_reason="stop")])


class Exchange:
    """Byte-level fake. Records every attempt; replays queued results or raises queued errors."""

    def __init__(self):
        self.results, self.calls = [], []

    def __call__(self, payload, *, timeout):
        self.calls.append((payload, timeout))
        result = self.results.pop(0)
        if isinstance(result, BaseException):
            raise result
        return result


class AdapterBase(Base):
    def setUp(self):
        super().setUp()
        self.exchange = Exchange()
        self.adapter_clock = None

    def adapter(self, root, **over):
        return tr.Transport(root, binding(**over), exchange=self.exchange,
                            clock=self.adapter_clock or self.clock)

    def new(self, root=None, **over):
        self.deps["transport"] = self.adapter(root or self.root, **over)
        self.last = super().new(root, **over)
        return self.last

    def reopen(self, old=None, root=None, **over):
        self.deps["transport"] = self.adapter(root or self.root, **over)  # fresh process
        return super().reopen(old, root, **over)

    def first(self, root=None):
        coord = self.new(root)
        coord.open_wave(1)
        return coord

    def receipt(self, root=None):
        return next(r for r in records(root or self.root) if r["kind"] == "receipt")["body"]

    def reserve(self, root=None):
        return next(r for r in records(root or self.root) if r["kind"] == "reserve")["body"]

    def assert_blocked_kept(self, root, pattern, sent=1):
        """Sticky block, exposure pending, nothing settled, no resend across two reopens."""
        self.last.close()
        coord = self.reopen(root=root)
        for _ in range(2):
            with self.assertRaisesRegex(co.Blocked, pattern):
                coord.step()
            coord = self.reopen(coord, root)
        summary = coord.summary()
        self.assertEqual((summary["calls"], summary["spent"]), (0, 0.0))
        self.assertGreater(summary["pending"], 0)
        self.assertNotIn("settle", kinds(root))
        self.assertNotIn("release", kinds(root))
        self.assertEqual(len(self.exchange.calls), sent)
        return summary


class PayloadTests(AdapterBase):
    def test_payload_identity_and_exact_receipt(self):
        self.exchange.results = [ok("pass:a"), ok("pass:b")]
        coord = self.first()
        coord.step()
        payload, timeout = self.exchange.calls[0]
        prompt = co.schema.messages(0)
        self.assertEqual(co.encode(self.reserve()["prompt"]), co.encode(prompt))
        self.assertEqual(payload, json.dumps(dict(model="sim-model", messages=prompt,
                                                  temperature=0.55, max_tokens=2000,
                                                  thinking=dict(type="disabled"))).encode("utf-8"))
        self.assertEqual(list(json.loads(payload)),
                         ["model", "messages", "temperature", "max_tokens", "thinking"])
        self.assertEqual(timeout, 120)
        self.assertEqual(self.receipt(), dict(rid=RID, response=dict(
            request_id=RID, model=VERSION, reply="pass:a", usage=USAGE)))
        self.assertNotIn(PROVIDER_ID, json.dumps(records(self.root)))  # local ID only
        self.review(coord, "contract")
        coord.step()
        blind = json.loads(self.exchange.calls[1][0])
        self.assertEqual((blind["temperature"], blind["max_tokens"]), (0.2, 1500))
        self.assertEqual(blind["messages"], co.schema.messages(0, co.schema.validate("pass:a")))
        self.review(coord, "pair")
        summary = coord.summary()
        self.assertEqual((summary["calls"], summary["spent"], summary["pending"]), (2, 2 * COST, 0.0))
        self.assertEqual(summary["rows"][0]["status"], "review")
        self.assertEqual(kinds(self.root).count("settle"), 2)

    def test_non_ascii_reply_is_preserved_unmodified(self):
        text = 'pass:{"body":"caf\u00e9 \u2014 \\u00e9"}\n'
        self.exchange.results = [ok(text)]
        self.first().step()
        self.assertEqual(self.receipt()["response"]["reply"], text)

    def test_drift_rejected_before_exchange(self):
        def edit(**change):
            return lambda r: r | change
        cases = {
            "id": edit(request_id="sim_ctx_02_author"),
            "role": edit(request_id="sim_ctx_01_blind"),
            "order": lambda r: r | dict(messages=r["messages"][::-1]),
            "content": lambda r: r | dict(messages=[r["messages"][0],
                                                    dict(r["messages"][1], content="other")]),
            "model": edit(model=VERSION),
            "tokens": edit(max_tokens=1500),
            "tokens_type": edit(max_tokens=2000.0),
            "temperature": edit(temperature=0.2),
            "thinking": edit(thinking=True),
            "thinking_type": edit(thinking=0),
            "extra": edit(stream=True),
            "missing": lambda r: {k: v for k, v in r.items() if k != "temperature"},
        }
        for name, mutate in cases.items():
            with self.subTest(name):
                root = self.tmp / name
                self.exchange.calls.clear()
                coord = self.first(root)
                adapter = self.deps["transport"]
                coord.transport = lambda req, a=adapter, m=mutate: a(m(req))
                with self.assertRaisesRegex(co.Blocked, "ambiguous send .*: Drift"):
                    coord.step()
                self.assertEqual(self.exchange.calls, [])
                self.assertEqual(kinds(root)[-3:], ["reserve", "dispatch", "block"])
                self.assert_blocked_kept(root, "ambiguous", sent=0)

    def test_no_pending_dispatch_or_repeat_is_refused(self):
        self.exchange.results = [ok("bad:1")]
        coord = self.first()
        adapter = self.deps["transport"]
        request = dict(request_id=RID, model="sim-model", messages=co.schema.messages(0),
                       max_tokens=2000, temperature=0.55, thinking=False)
        with self.assertRaisesRegex(tr.Drift, "no dispatch pending"):
            adapter(request)  # wave open, nothing reserved
        coord.step()
        with self.assertRaisesRegex(tr.Drift, "repeat"):
            adapter(request)  # same object: in-memory guard
        with self.assertRaisesRegex(tr.Drift, "no dispatch pending"):
            self.adapter(self.root)(request)  # fresh object: journal shows it settled
        self.assertEqual(len(self.exchange.calls), 1)

    def test_repeat_guard_after_lost_receipt(self):
        """Dispatch durable, receipt never recorded: only the in-memory guard can see the send."""
        self.exchange.results = [ok("bad:1")]
        self.deps["fault"] = crash_at("returned")
        coord = self.first()
        adapter = self.deps["transport"]
        with self.assertRaises(Crash):
            coord.step()
        request = dict(request_id=RID, model="sim-model", messages=co.schema.messages(0),
                       max_tokens=2000, temperature=0.55, thinking=False)
        with self.assertRaisesRegex(tr.Drift, "repeat"):
            adapter(request)
        self.deps["fault"] = None
        coord.close()
        self.assert_blocked_kept(self.root, "uncertain send " + RID)

    def test_binding_drift_in_adapter_is_refused(self):
        coord = co.Coordinator.create(self.root, binding(), **(self.deps | dict(
            transport=self.adapter(self.root, version="other-version"))))
        self.addCleanup(coord.close)
        coord.open_wave(1)
        with self.assertRaisesRegex(co.Blocked, "Drift"):
            coord.step()
        self.assertEqual(self.exchange.calls, [])


class WindowTests(AdapterBase):
    def test_window_closes_inside_adapter(self):
        """The coordinator's clock stays open; only the adapter's own recheck sees the close."""
        cases = {"after_end": SAT.replace(hour=23), "margin": SAT.replace(hour=22, minute=55),
                 "before_start": SAT.replace(day=18), "naive": SAT.replace(tzinfo=None)}
        for name, when in cases.items():
            with self.subTest(name):
                root = self.tmp / name
                self.exchange.calls.clear()
                self.adapter_clock = Clock(when)
                coord = self.first(root)
                self.adapter_clock = None
                with self.assertRaisesRegex(co.Blocked, f"ambiguous send {RID}: WindowClosed"):
                    coord.step()
                self.assertEqual(self.exchange.calls, [])
                self.assert_blocked_kept(root, "ambiguous", sent=0)

    def test_open_window_edge_is_sent(self):
        self.adapter_clock = Clock(SAT.replace(hour=22, minute=54, second=59))
        self.exchange.results = [ok("bad:1")]
        self.first().step()
        self.assertEqual(len(self.exchange.calls), 1)


class FailureTests(AdapterBase):
    def run_case(self, root, result):
        self.exchange.calls.clear()
        self.exchange.results = [result]
        coord = self.first(root)
        with self.assertRaises(co.Blocked) as caught:
            coord.step()
        self.assertEqual(len(self.exchange.calls), 1)
        return str(caught.exception)

    def test_exchange_exceptions_block_once(self):
        for name, error, cls in (("timeout", TimeoutError(), "TimedOut"),
                                 ("reset", ConnectionResetError(), "LostResponse"),
                                 ("eof", EOFError(), "LostResponse"),
                                 ("oserror", OSError("Authorization: Bearer sk-secret00"),
                                  "LostResponse")):
            with self.subTest(name):
                root = self.tmp / name
                reason = self.run_case(root, error)
                self.assertRegex(reason, f"ambiguous send {RID}: {cls}$")
                self.assertNotIn("receipt", kinds(root))
                self.assertNotIn("secret", json.dumps(records(root)))
                self.assert_blocked_kept(root, "ambiguous")

    def test_invalid_envelopes_are_saved_and_block(self):
        cases = {
            "redirect": (tr.Exchanged(307, b"Location: https://elsewhere\n"), "redirect not followed"),
            "rate": (tr.Exchanged(429, b'{"error":"rate"}'), "rate limited"),
            "server": (tr.Exchanged(500, b"oops"), "server error"),
            "gateway": (tr.Exchanged(503, b""), "server error"),
            "client": (tr.Exchanged(401, b"Bearer sk-abcdefghijkl"), "client error"),
            "status": (tr.Exchanged(204, b""), "unexpected status"),
            "not_json": (tr.Exchanged(200, b"pass:a"), "body not JSON"),
            "nan": (tr.Exchanged(200, json.dumps(envelope("x", usage=dict(
                USAGE, completion_tokens=float("nan")))).encode()), "body not JSON"),
            "utf8": (tr.Exchanged(200, b"\xff\xfe"), "body not JSON"),
            "array": (tr.Exchanged(200, b"[]"), "envelope not an object"),
            "no_id": (ok("x", id=""), "provider id missing"),
            "no_model": (tr.Exchanged(200, json.dumps({k: v for k, v in envelope("x").items()
                                                      if k != "model"}).encode()), "model missing"),
            "no_usage": (tr.Exchanged(200, json.dumps({k: v for k, v in envelope("x").items()
                                                      if k != "usage"}).encode()), "usage missing"),
            "no_choice": (ok("x", choices=[]), "choices"),
            "two_choices": (ok("x", choices=envelope("x")["choices"] * 2), "choices"),
            "role": (message(role="user"), "message"),
            "null_content": (message(content=None), "content not text"),
            "thinking": (message(reasoning_content="hidden"), "thinking output"),
            "tools": (message(tool_calls=[{"id": "t"}]), "tool calls"),
            "result_type": ("pass:a", "exchange result str"),
            "status_type": (tr.Exchanged("200", b"{}"), "exchange result fields"),
        }
        for name, (result, why) in cases.items():
            with self.subTest(name):
                root = self.tmp / name
                reason = self.run_case(root, result)
                self.assertRegex(reason, f"invalid receipt {RID}: receipt shape")
                self.assertEqual(kinds(root)[-2:], ["receipt", "block"])
                saved = self.receipt(root)["response"]
                self.assertEqual((saved["request_id"], saved["invalid_envelope"]), (RID, why))
                self.assertNotIn("headers", saved)
                self.assertNotIn("sk-abcdefghijkl", json.dumps(saved))
                if name == "no_usage":
                    self.assertEqual(saved["provider"], dict(id=PROVIDER_ID, model=VERSION))
                if name == "no_model":
                    self.assertNotIn("model", saved["provider"])
                if name == "redirect":
                    self.assertEqual(saved["status"], 307)
                self.assert_blocked_kept(root, "invalid receipt")

    def test_ambiguous_billing_fields_never_settle(self):
        body = ok("pass:a").body
        for name, invalid in {
            "model": b'{"model":"wrong",' + body[1:],
            "usage": body.replace(b'"prompt_tokens":', b'"prompt_tokens":99,"prompt_tokens":'),
            "overflow": body.replace(b'"prompt_tokens": 10', b'"prompt_tokens": 1e999'),
            "unicode": body.replace(b'pass:a', br'\ud800'),
        }.items():
            with self.subTest(name):
                root = self.tmp / name
                self.run_case(root, tr.Exchanged(200, invalid))
                saved = self.receipt(root)["response"]
                self.assertEqual(saved["body_sha256"], tr.hashlib.sha256(invalid).hexdigest())
                self.assertNotIn("provider", saved)
                self.assert_blocked_kept(root, "invalid receipt")

    def test_credential_echo_never_reaches_journal(self):
        token = "sk-synthetic123"
        for name, result in {
            "error": tr.Exchanged(401, token.encode()),
            "invalid": ok("x", choices=[], id=token),
            "usage": ok("pass:a", usage=USAGE | {"extra": [token]}),
            "reply": ok("Bearer\t" + token),
        }.items():
            with self.subTest(name):
                root = self.tmp / name
                self.run_case(root, result)
                self.assertNotIn(token, json.dumps(records(root)))
                self.assertIn("body_sha256", self.receipt(root)["response"])
                self.assert_blocked_kept(root, "invalid receipt")

    def test_usage_and_version_mismatch_keep_raw_evidence(self):
        cases = {"version": (dict(model="sim-version-2"), "model version"),
                 "split": (dict(usage=dict(USAGE, prompt_cache_hit_tokens=3)), "split"),
                 "total": (dict(usage=dict(USAGE, total_tokens=99)), "total_tokens"),
                 "no_split": (dict(usage=dict(prompt_tokens=10, completion_tokens=5)), "cache-split"),
                 "bound": (dict(usage=dict(USAGE, completion_tokens=2001, total_tokens=2011)),
                           "max_tokens"),
                 "zero": (dict(usage=dict(USAGE, completion_tokens=0, total_tokens=10)), "zero"),
                 "null_usage": (dict(usage=None), "non-dict")}
        for name, (over, why) in cases.items():
            with self.subTest(name):
                root = self.tmp / name
                reason = self.run_case(root, ok("pass:a", **over))
                self.assertRegex(reason, f"invalid receipt {RID}: .*{why}")
                saved = self.receipt(root)["response"]
                expected = envelope("pass:a", **over)
                self.assertEqual(saved, dict(request_id=RID, model=expected["model"],
                                             reply="pass:a", usage=expected["usage"]))
                self.assert_blocked_kept(root, "invalid receipt")

    def test_billed_malformed_candidate_settles_once_and_is_rejected(self):
        self.exchange.results = [ok("{not json"), ok("")]
        coord = self.first()
        summary = coord.step()
        self.assertEqual((summary["calls"], summary["spent"], summary["pending"]), (1, COST, 0.0))
        self.assertEqual(summary["rows"][0]["status"], "rejected")
        summary = coord.step()  # empty text is still billed candidate text
        self.assertEqual((summary["calls"], summary["spent"]), (2, 2 * COST))
        self.assertEqual(kinds(self.root).count("settle"), 2)
        coord = self.reopen(coord)
        self.assertEqual(coord.summary()["spent"], 2 * COST)
        self.assertEqual(len(self.exchange.calls), 2)


class RestartTests(AdapterBase):
    def test_restart_at_each_boundary(self):
        for point, sent, outcome in (("reserved", 1, "sent"), ("dispatched", 0, "uncertain"),
                                     ("returned", 1, "uncertain"), ("receipt", 1, "settled"),
                                     ("settled", 1, "settled")):
            with self.subTest(point):
                root = self.tmp / point
                self.exchange.calls.clear()
                self.exchange.results = [ok("bad:1")]
                self.deps["fault"] = crash_at(point)
                coord = self.first(root)
                with self.assertRaises(Crash):
                    coord.step()
                self.deps["fault"] = None
                coord.close()
                if outcome == "uncertain":
                    self.assert_blocked_kept(root, "uncertain send " + RID, sent=sent)
                    continue
                coord = self.reopen(root=root)
                if point == "reserved":
                    self.assertEqual(kinds(root)[-2:], ["reserve", "release"])
                coord.step()
                coord = self.reopen(coord, root)
                summary = coord.summary()
                self.assertEqual((summary["calls"], summary["spent"], summary["pending"]),
                                 (1, COST, 0.0))
                self.assertEqual(summary["rows"][0]["status"], "rejected")
                self.assertEqual(kinds(root).count("settle"), 1)
                self.assertEqual(len(self.exchange.calls), sent)


class ConstructionTests(AdapterBase):
    def test_refusals(self):
        client = Mock(spec=co.api.DeepSeekClient)
        bound = Mock()
        bound.__self__ = client
        cases = {
            "live_root": (dict(root=co.checks.ROOT / "sim"), "outside the pilot data"),
            "namespace": (dict(root=self.tmp / co.launcher.NAMESPACE), "outside the pilot data"),
            "simulation": (dict(binding=binding(simulation=False)), "simulation only"),
            "real_namespace": (dict(binding=binding(namespace=co.launcher.NAMESPACE)), "namespace"),
            "client": (dict(exchange=client), "fake exchange only"),
            "bound": (dict(exchange=bound), "fake exchange only"),
            "callable": (dict(exchange=None), "fake exchange only"),
            "clock": (dict(clock="now"), "clock"),
            "timeout": (dict(timeout_s=301), "margin"),
            "timeout_zero": (dict(timeout_s=0), "margin"),
            "timeout_bool": (dict(timeout_s=True), "margin"),
        }
        for name, (over, why) in cases.items():
            with self.subTest(name):
                kw = dict(root=self.root, binding=binding(), exchange=self.exchange,
                          clock=self.clock) | over
                with self.assertRaisesRegex(co.Refused, why):
                    tr.Transport(kw.pop("root"), kw.pop("binding"), **kw)
        tr.Transport(self.root, binding(), exchange=self.exchange, clock=self.clock, timeout_s=300)

    def test_module_has_no_network_or_credential_access(self):
        tree = ast.parse(Path(tr.__file__).read_text())
        names = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import)
                 for a in n.names}
        names |= {n.module.split(".")[0] for n in ast.walk(tree)
                  if isinstance(n, ast.ImportFrom) and n.module}
        self.assertFalse(names & {"urllib", "http", "socket", "ssl", "subprocess", "requests",
                                  "httpx", "os"})
        source = Path(tr.__file__).read_text()
        for word in ("load_api_key", "environ", "Authorization", "_headers", "chat("):
            self.assertNotIn(word, source)


if __name__ == "__main__":
    unittest.main()
