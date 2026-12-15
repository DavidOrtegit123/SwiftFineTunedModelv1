"""Offline tests for the durable context pilot coordinator. Fake transport, clock and sandbox only.

Candidate payloads are opaque placeholders. No teacher text, Swift execution or training solutions.
"""
import datetime as dt
import json
import shutil
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from data_gen import round4_context_checks as c
from data_gen import round4_context_coordinator as co
from tests.test_round4_context_preflight import ARCHIVE

UTC = dt.timezone.utc
SAT = dt.datetime(2026, 12, 19, 12, 0, tzinfo=UTC)
VERSION = "sim-version"
RATES = [0.003, 0.15, 0.6]
AUTHOR = dict.fromkeys(co.schema.CONTRACT, "opaque") | dict(body="opaque-a", wrong="opaque-w",
                                                           cases=["a1", "a2", "a3"])
BLIND = dict(body="opaque-b", cases=["b1", "b2", "b3", "b4"])
COST = co.charge(RATES, 0, 10, 5)


def binding(**over):
    b = dict(namespace="sim_ctx", simulation=True, prompts=co.launcher.PROMPTS, model="sim-model",
             version=VERSION, rates=list(RATES),
             window=dict(start="2026-12-19T00:00:00+00:00", end="2026-12-19T23:00:00+00:00",
                         margin_minutes=5),
             limits=list(co.LIMITS), cap_usd=0.05, prior_cumulative_usd=0.0, ceiling_usd=1.0,
             wave_size=4, max_authors=12, max_reviews=6)
    b.update(over)
    return b


class Crash(Exception):
    """Simulated process death at a named boundary."""


def crash_at(point):
    def fault(p):
        if p == point:
            raise Crash(p)
    return fault


class Clock:
    def __init__(self, now=SAT):
        self.now, self.queue = now, []

    def __call__(self):
        return self.queue.pop(0) if self.queue else self.now


class Transport:
    def __init__(self):
        self.replies, self.requests, self.mutate = [], [], None

    def __call__(self, request):
        self.requests.append(request)
        response = dict(request_id=request["request_id"], model=VERSION, reply=self.replies.pop(0),
                        usage=dict(prompt_tokens=10, prompt_cache_hit_tokens=0,
                                   prompt_cache_miss_tokens=10, completion_tokens=5))
        return self.mutate(response) if self.mutate else response


def fake_evaluate(reply, rid, author, blocked, pool, index, tokenizer, source):
    kind = reply.split(":")[0]
    if kind == "dup":
        raise c.Reject("duplicate mock")
    if kind == "infra":
        raise RuntimeError("sandbox down")
    if kind != "pass":
        raise c.Reject("invalid JSON")
    return (AUTHOR if author is None else BLIND), [], [dict(id=rid, v=reply, source=source),
                                                       dict(id=rid, kind="unit_assert", v=reply)]


def records(root):
    return [json.loads(f.read_bytes()) for f in sorted((root / "journal").glob("*.json"))]


def kinds(root):
    return [r["kind"] for r in records(root)]


def rechain(root, seq, mutate):
    """Sophisticated tamper: edit one record and recompute every later chain link."""
    prev = ""
    for f in sorted((root / "journal").glob("*.json")):
        rec = json.loads(f.read_bytes())
        if rec["seq"] == seq:
            mutate(rec)
        rec["prev"] = prev
        data = co.encode(rec)
        f.write_bytes(data)
        prev = co.sha(data)


class Base(unittest.TestCase):
    FAKE_EVALUATE = MOCK_ARCHIVE = True

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.root = self.tmp / "sim"
        self.clock, self.transport = Clock(), Transport()
        self.deps = dict(transport=self.transport, clock=self.clock,
                         pool=Mock(spec=c.CompilePool, image=c.IMAGE), index=Mock(), tokenizer=Mock())
        patches = [(co.api.DeepSeekClient, "__init__", dict(side_effect=AssertionError("client")))]
        if self.MOCK_ARCHIVE:
            patches += [(co.launcher, "verify_archive", dict(return_value=({}, []))),
                        (co.launcher, "archived_replies", dict(return_value=set())),
                        (co.schema, "validate",
                         dict(side_effect=lambda raw, author=None: AUTHOR if author is None else BLIND))]
        if self.FAKE_EVALUATE:
            patches.append((co.launcher, "evaluate", dict(side_effect=fake_evaluate)))
        for target, name, kw in patches:
            p = patch.object(target, name, **kw)
            p.start()
            self.addCleanup(p.stop)

    def new(self, root=None, **over):
        coord = co.Coordinator.create(root or self.root, binding(**over), **self.deps)
        self.addCleanup(coord.close)
        return coord

    def reopen(self, old=None, root=None, **over):
        if old is not None:
            old.close()
        coord = co.Coordinator.open(root or self.root, binding(**over), **self.deps)
        self.addCleanup(coord.close)
        return coord

    def ledger(self, root=None):
        return json.loads(((root or self.root) / "ledger.json").read_bytes())

    def review(self, coord, stage, decision=True):
        pending = coord.pending_review()
        self.assertEqual(pending["stage"], stage)
        return coord.review(stage, pending["key"], decision, stage + " reviewed")


class FlowTests(Base):
    def test_closed_writer_cannot_send(self):
        old = self.new()
        old.open_wave(1)
        self.reopen(old)
        self.transport.replies = ["bad"]
        with self.assertRaisesRegex(co.Refused, "closed"):
            old.step()
        self.assertFalse(self.transport.requests)

    def test_fold_controls_review_gate(self):
        coord = self.new()
        coord.open_wave(1)
        self.transport.replies = ["pass:a", "bad"]
        coord.step()
        coord.state.cur.update(stage="request", author_ok=True)
        with self.assertRaisesRegex(co.Gate, "contract"):
            coord.step()
        self.assertEqual(len(self.transport.requests), 1)

    def test_history_failure_blocks_next_send(self):
        coord = self.new()
        coord.open_wave(1)
        self.transport.replies = ["pass:a", "pass:b"]
        coord.step()
        self.review(coord, "contract")
        coord.step()
        coord.index.add_record.side_effect = RuntimeError("index failure")
        with self.assertRaisesRegex(co.Blocked, "history"):
            self.review(coord, "pair")
        coord.index.add_record.side_effect = None
        with self.assertRaises(co.Blocked):
            coord.step()
        with self.assertRaises(co.Blocked):
            self.reopen(coord).step()
        self.assertEqual(len(self.transport.requests), 2)

    def test_remaining_slots_repeat_accepted_topic(self):
        coord = self.new()
        self.transport.replies = ["bad"] * 3 + ["pass:a", "pass:b"] + ["bad"] * 6
        for i in range(10):
            if i % 4 == 0:
                coord.open_wave(i // 4 + 1)
            coord.step()
            if i == 3:
                self.review(coord, "contract")
                coord.step()
                self.review(coord, "pair")
        # Only Collections and the already accepted Concurrency topic remain.
        with self.assertRaisesRegex(co.Terminal, "unreachable"):
            self.reopen(coord).step()
        self.assertEqual(len(self.transport.requests), 11)

    def test_contiguous_waves_across_recreation(self):
        self.transport.replies = [f"bad:{i}" for i in range(4)] + [f"pass:{i}" for i in range(6)]
        coord = self.new()
        coord.open_wave(1)
        for _ in range(4):
            coord = self.reopen(coord)
            coord.step()
        coord = self.reopen(coord)
        with self.assertRaisesRegex(co.Gate, "wave 2"):
            coord.step()
        coord.open_wave(2)
        for _ in range(3):
            coord = self.reopen(coord)
            coord.step()
            coord = self.reopen(coord)
            with self.assertRaisesRegex(co.Gate, "contract review"):
                coord.step()
            self.review(coord, "contract")
            coord = self.reopen(coord)
            coord.step()
            coord = self.reopen(coord)
            credited = len(coord.summary()["rows"])
            self.review(coord, "pair")
            self.assertEqual(len(coord.summary()["rows"]), credited + 1)  # credit only after review
        summary = coord.summary()
        self.assertEqual(summary["stop"], "target")
        self.assertEqual([r["status"] for r in summary["rows"]], ["rejected"] * 4 + ["review"] * 3)
        self.assertEqual(summary["rows"][-1]["counts"], [3, 4])
        ids = [r["request_id"] for r in self.transport.requests]
        self.assertEqual(ids, [f"sim_ctx_{i:02}_author" for i in range(1, 5)]
                         + [f"sim_ctx_{i:02}_{role}" for i in range(5, 8) for role in ("author", "blind")])
        self.assertEqual([r["temperature"] for r in self.transport.requests[4:6]], [0.55, 0.2])
        expected = 0.0
        for _ in range(10):
            expected += COST
        self.assertEqual((summary["calls"], summary["spent"], summary["pending"]), (10, expected, 0.0))
        self.assertEqual(summary["tokens"], [0, 100, 50])
        self.assertEqual(self.ledger()["spent"], expected)
        self.deps["index"] = Mock()
        coord = self.reopen(coord)
        self.assertEqual(self.deps["index"].add_record.call_count, 12)  # 3 pairs, both pairs' views
        with self.assertRaisesRegex(co.Terminal, "target"):
            coord.step()
        with self.assertRaises(co.Terminal):
            coord.open_wave(3)
        self.assertEqual(len(self.transport.requests), 10)

    def test_zero_gain_and_duplicate_stops_persist(self):
        self.transport.replies = [f"bad:{i}" for i in range(9)]
        coord = self.new()
        for wave in (1, 2):
            coord.open_wave(wave)
            for _ in range(4):
                coord.step()
        self.assertEqual(coord.summary()["stop"], "zero_gain")
        coord = self.reopen(coord)
        with self.assertRaisesRegex(co.Terminal, "zero_gain"):
            coord.step()
        self.assertEqual(len(self.transport.requests), 8)
        self.assertEqual(kinds(self.root)[-1], "stop")

        root = self.tmp / "dup"
        self.transport.replies = ["dup:0", "bad:1", "bad:2", "bad:3", "bad:4"]
        coord = self.new(root)
        coord.open_wave(1)
        for _ in range(3):
            coord.step()
            self.assertEqual(coord.summary()["stop"], "")  # only judged at the wave boundary
        coord.step()
        self.assertEqual(coord.summary()["stop"], "duplicate_limit")
        coord = self.reopen(coord, root)
        with self.assertRaises(co.Terminal):
            coord.open_wave(2)
        self.assertEqual(len(self.transport.requests), 12)

    def test_stop_rederived_after_crash_before_stop_record(self):
        self.transport.replies = [f"bad:{i}" for i in range(8)]
        coord = self.new()
        for wave in (1, 2):
            coord.open_wave(wave)
            for _ in range(4):
                coord.step()
        coord.close()
        last = sorted((self.root / "journal").glob("*.json"))[-1]
        self.assertEqual(json.loads(last.read_bytes())["kind"], "stop")
        last.unlink()
        state, _ = co.load(self.root)
        (self.root / "ledger.json").write_bytes(co.encode(state.snapshot()))
        coord = self.reopen()
        self.assertEqual((coord.summary()["stop"], kinds(self.root)[-1]), ("zero_gain", "stop"))
        coord.close()
        rechain(self.root, len(kinds(self.root)), lambda r: r["body"].update(reason="complete"))
        with self.assertRaisesRegex(co.Corrupt, "stop not recorded"):
            self.reopen()

    def test_review_gates(self):
        self.transport.replies = ["pass:a", "pass:b", "pass:c", "pass:d"]
        coord = self.new()
        coord.open_wave(1)
        coord.step()
        key = coord.pending_review()["key"]
        for args, why in [(("pair", key, True, "x"), "no such review"),
                          (("contract", "0" * 64, True, "x"), "review key"),
                          (("contract", key, 1, "x"), "review decision"),
                          (("contract", key, True, " "), "review decision")]:
            with self.assertRaisesRegex(co.Refused, why):
                coord.review(*args)
        coord = self.reopen(coord)
        self.review(coord, "contract", False)
        self.assertEqual(coord.summary()["rows"][0]["reason"], "contract review")
        coord.step()
        self.review(coord, "contract")
        coord.step()
        self.assertEqual(len(coord.summary()["rows"]), 1)
        self.review(coord, "pair", False)
        row = coord.summary()["rows"][1]
        self.assertEqual((row["status"], row["accepted"]), ("review", False))
        self.assertEqual(len(self.transport.requests), 3)


class RestartTests(Base):
    def test_restart_at_reservation_releases_and_sends_once(self):
        self.transport.replies = ["bad:1"]
        self.deps["fault"] = crash_at("reserved")
        coord = self.new()
        coord.open_wave(1)
        with self.assertRaises(Crash):
            coord.step()
        with self.assertRaisesRegex(co.Refused, "reopen"):
            coord.step()
        self.deps["fault"] = None
        coord = self.reopen(coord)
        self.assertEqual(kinds(self.root)[-2:], ["reserve", "release"])
        self.assertEqual(coord.summary()["pending"], 0.0)
        coord.step()
        self.assertEqual((len(self.transport.requests), coord.summary()["calls"]), (1, 1))

    def test_uncertain_send_blocks_across_restarts(self):
        for point, sent in (("dispatched", 0), ("returned", 1)):
            with self.subTest(point=point):
                root = self.tmp / point
                self.transport.requests.clear()
                self.transport.replies = ["bad:1"]
                self.deps["fault"] = crash_at(point)
                coord = self.new(root)
                coord.open_wave(1)
                with self.assertRaises(Crash):
                    coord.step()
                self.deps["fault"] = None
                coord = self.reopen(coord, root)
                summary = coord.summary()
                self.assertEqual(summary["block"], "uncertain send sim_ctx_01_author")
                self.assertGreater(summary["pending"], 0)  # exposure is kept, never released
                for _ in range(2):
                    with self.assertRaisesRegex(co.Blocked, "uncertain"):
                        coord.step()
                    coord = self.reopen(coord, root)
                self.assertEqual(len(self.transport.requests), sent)
                self.assertNotIn("release", kinds(root))

    def test_transport_error_is_ambiguous(self):
        coord = self.new()
        coord.open_wave(1)
        with self.assertRaisesRegex(co.Blocked, "ambiguous send"):
            coord.step()  # no reply queued: the fake raises after the boundary
        coord = self.reopen(coord)
        with self.assertRaises(co.Blocked):
            coord.step()
        self.assertEqual(len(self.transport.requests), 1)

    def test_restart_at_receipt_and_settlement(self):
        for point in ("receipt", "settled"):
            with self.subTest(point=point):
                root = self.tmp / point
                self.transport.requests.clear()
                self.transport.replies = ["bad:1"]
                self.deps["fault"] = crash_at(point)
                coord = self.new(root)
                coord.open_wave(1)
                with self.assertRaises(Crash):
                    coord.step()
                self.deps["fault"] = None
                coord = self.reopen(coord, root)
                self.assertEqual(coord.summary()["stage"], "evaluate")
                self.assertEqual(kinds(root).count("settle"), 1)
                coord.step()  # local evaluation only
                summary = coord.summary()
                self.assertEqual((summary["calls"], summary["spent"]), (1, COST))
                self.assertEqual(summary["rows"][0]["status"], "rejected")
                self.assertEqual(len(self.transport.requests), 1)

    def test_second_writer_and_prior_state(self):
        coord = self.new()
        with self.assertRaisesRegex(co.Refused, "second writer"):
            co.Coordinator.open(self.root, binding(), **self.deps)
        with self.assertRaisesRegex(co.Refused, "prior state"):
            co.Coordinator.create(self.root, binding(), **self.deps)
        coord.close()
        with self.assertRaisesRegex(co.Refused, "prior state"):
            co.Coordinator.create(self.root, binding(), **self.deps)
        self.reopen().close()


class AccountingTests(Base):
    def test_window_closes_during_dispatch_write(self):
        self.clock.queue = [SAT, SAT, SAT.replace(hour=23)]
        self.transport.replies = ["bad"]
        coord = self.new()
        coord.open_wave(1)
        with self.assertRaisesRegex(co.Blocked, "window"):
            coord.step()
        with self.assertRaises(co.Blocked):
            self.reopen(coord).step()
        self.assertFalse(self.transport.requests)

    def test_cache_hit_cannot_exceed_reserved_rate(self):
        with self.assertRaisesRegex(co.Refused, "rates"):
            self.new(rates=[0.2, 0.1, 0.6])

    def test_malformed_but_billed_reply_is_charged(self):
        self.transport.replies = ["{not json"]
        coord = self.new()
        coord.open_wave(1)
        summary = coord.step()
        self.assertEqual((summary["calls"], summary["spent"]), (1, COST))
        self.assertEqual(summary["rows"][0]["reason"], "invalid JSON")
        receipt = next(r for r in records(self.root) if r["kind"] == "receipt")
        self.assertEqual(receipt["body"]["response"]["reply"], "{not json")

    def test_invalid_receipts_are_saved_and_block(self):
        def usage(**change):
            return lambda r: r | dict(usage=r["usage"] | change)
        cases = {"identity": lambda r: r | dict(request_id="sim_ctx_02_author"),
                 "version": lambda r: r | dict(model="other"),
                 "shape": lambda r: r | dict(extra=1),
                 "split": lambda r: r | dict(usage=dict(prompt_tokens=10, completion_tokens=5)),
                 "sum": usage(prompt_cache_hit_tokens=3),
                 "bound": usage(completion_tokens=2001),
                 "zero": usage(completion_tokens=0),
                 "object": lambda r: object()}
        for name, mutate in cases.items():
            with self.subTest(name):
                root = self.tmp / name
                self.transport.requests.clear()
                self.transport.replies = ["pass:raw"]
                self.transport.mutate = mutate
                coord = self.new(root)
                coord.open_wave(1)
                with self.assertRaisesRegex(co.Blocked, "invalid receipt"):
                    coord.step()
                self.assertEqual(kinds(root)[-2:], ["receipt", "block"])
                self.assertNotIn("settle", kinds(root))
                coord = self.reopen(coord, root)
                with self.assertRaises(co.Blocked):
                    coord.step()
                self.assertEqual(coord.summary()["calls"], 0)
                self.assertGreater(coord.summary()["pending"], 0)
                self.assertEqual(len(self.transport.requests), 1)
        self.transport.mutate = None

    def test_infrastructure_failure_blocks(self):
        self.transport.replies = ["infra:1"]
        coord = self.new()
        coord.open_wave(1)
        with self.assertRaisesRegex(co.Blocked, "infrastructure"):
            coord.step()
        coord = self.reopen(coord)
        with self.assertRaises(co.Blocked):
            coord.step()
        self.assertEqual((coord.summary()["spent"], len(self.transport.requests)), (COST, 1))

    def test_insufficient_reserve_is_terminal_without_transport(self):
        reserve = co.reserve_usd(RATES, co.schema.messages(0), co.LIMITS[0])
        # The binding requires prior + cap <= ceiling, so the cap binds first; ceiling is defense in depth.
        for name, over in (("cap", dict(cap_usd=reserve / 2)),
                           ("prior", dict(cap_usd=reserve / 2, prior_cumulative_usd=0.9))):
            with self.subTest(name):
                root = self.tmp / name
                coord = self.new(root, **over)
                coord.open_wave(1)
                with self.assertRaisesRegex(co.Terminal, "budget"):
                    coord.step()
                self.assertEqual(kinds(root)[-2:], ["budget", "stop"])
                coord = self.reopen(coord, root, **over)
                with self.assertRaises(co.Terminal):
                    coord.step()
        self.assertEqual(self.transport.requests, [])
        self.transport.replies = ["bad:1"]
        coord = self.new(self.tmp / "exact", cap_usd=reserve)
        coord.open_wave(1)
        coord.step()  # exact fit is allowed
        self.assertEqual(len(self.transport.requests), 1)

    def test_window_edges(self):
        self.transport.replies = ["bad:1", "bad:2", "bad:3"]
        coord = self.new()
        coord.open_wave(1)
        for when in (dt.datetime(2026, 12, 18, 23, 59, tzinfo=UTC),
                     dt.datetime(2026, 12, 19, 22, 55, tzinfo=UTC), SAT.replace(tzinfo=None)):
            self.clock.now = when
            seq = coord.summary()["seq"]
            with self.assertRaisesRegex(co.Paused, "window"):
                coord.step()
            self.assertEqual(coord.summary()["seq"], seq)  # nothing recorded
        self.clock.now = dt.datetime(2026, 12, 19, 0, 0, tzinfo=UTC)
        coord.step()
        self.clock.now = dt.datetime(2026, 12, 19, 22, 54, 59, tzinfo=UTC)
        coord.step()
        self.clock.queue = [SAT, dt.datetime(2026, 12, 19, 22, 56, tzinfo=UTC)]
        with self.assertRaisesRegex(co.Paused, "closed before send"):
            coord.step()
        self.assertEqual(kinds(self.root)[-2:], ["reserve", "release"])
        self.clock.now = SAT
        coord = self.reopen(coord)
        coord.step()
        self.assertEqual(len(self.transport.requests), 3)

        root = self.tmp / "weekday"
        monday = dict(start="2026-12-14T00:00:00+00:00", end="2026-12-14T12:00:00+00:00",
                      margin_minutes=5)
        self.transport.replies = ["bad:4"]
        coord = self.new(root, window=monday)
        coord.open_wave(1)
        for when in ((0, 55), (2, 0), (5, 55)):
            self.clock.now = dt.datetime(2026, 12, 14, *when, tzinfo=UTC)
            with self.assertRaises(co.Paused):
                coord.step()
        self.clock.now = dt.datetime(2026, 12, 14, 0, 54, tzinfo=UTC)
        coord.step()
        self.assertEqual(len(self.transport.requests), 4)
        dispatch = next(r for r in records(root) if r["kind"] == "dispatch")
        self.assertEqual(dispatch["body"]["at"], "2026-12-14T00:54:00+00:00")


class IntegrityTests(Base):
    def build(self):
        self.transport.replies = ["bad:1", "bad:2"]
        coord = self.new()
        coord.open_wave(1)
        coord.step()
        coord.step()
        coord.close()
        self.assertEqual(kinds(self.root), ["bind", "wave"] + ["reserve", "dispatch", "receipt",
                                                                 "settle", "outcome"] * 2)

    def copy(self, name):
        root = self.tmp / name
        shutil.copytree(self.root, root)
        return root

    def test_chain_tampering_is_corrupt_and_sticky(self):
        self.build()
        def edit(seq, mutate):
            def apply(root):
                path = root / "journal" / f"{seq:06}.json"
                rec = json.loads(path.read_bytes())
                mutate(rec)
                path.write_bytes(co.encode(rec))
            return apply
        def swap(root):
            a, b = (root / "journal" / f"{n:06}.json" for n in (3, 4))
            da, db = a.read_bytes(), b.read_bytes()
            a.write_bytes(db)
            b.write_bytes(da)
        def repeat(root):
            for n in range(3, 8):
                data = (root / "journal" / f"{n:06}.json").read_bytes()
                (root / "journal" / f"{n + 10:06}.json").write_bytes(data)
        variants = {
            "gap": lambda r: (r / "journal" / "000005.json").unlink(),
            "reversed": swap,
            "repeated": repeat,
            "prompt": edit(3, lambda x: x["body"]["prompt"][1].update(content="x")),
            "usage": edit(5, lambda x: x["body"]["response"]["usage"].update(completion_tokens=6)),
            "cap": edit(1, lambda x: x["body"].update(cap_usd=9.0)),
            "truncated": lambda r: (r / "journal" / "000006.json").write_bytes(b'{"seq":6'),
            "reformatted": lambda r: (r / "journal" / "000006.json").write_text(
                json.dumps(json.loads((r / "journal" / "000006.json").read_bytes()), indent=1)),
            "foreign journal": lambda r: (r / "journal" / "notes.txt").write_text("x"),
            "foreign root": lambda r: (r / "extra.json").write_text("{}"),
        }
        for name, tamper in variants.items():
            with self.subTest(name):
                root = self.copy(name)
                tamper(root)
                for _ in range(2):
                    with self.assertRaises(co.Corrupt):
                        self.reopen(root=root)
        self.assertEqual(len(self.transport.requests), 2)

    def test_rechained_tampering_fails_semantic_checks(self):
        self.build()
        def prompt(rec):
            rec["body"]["prompt"][1]["content"] += " extra"
            rec["body"]["prompt_sha"] = co.digest(rec["body"]["prompt"])
        variants = {
            "prompt": (3, prompt, "reservation binding"),
            "reserve": (3, lambda r: r["body"].update(reserve=r["body"]["reserve"] / 2), "reservation binding"),
            "usage": (5, lambda r: r["body"]["response"]["usage"].update(completion_tokens=6), "settlement"),
            "cost": (6, lambda r: r["body"].update(cost=0.0), "settlement"),
            "identity": (5, lambda r: r["body"]["response"].update(request_id="x"), "invalid receipt"),
            "late dispatch": (4, lambda r: r["body"].update(at="2026-12-19T22:58:00+00:00"), "dispatch"),
            "outcome": (7, lambda r: r["body"].update(reply="0" * 64), "outcome binding"),
            "slot": (8, lambda r: r["body"].update(slot=0), "reservation binding"),
        }
        for name, (seq, mutate, why) in variants.items():
            with self.subTest(name):
                root = self.copy(name)
                rechain(root, seq, mutate)
                with self.assertRaisesRegex(co.Corrupt, why):
                    self.reopen(root=root)
        root = self.copy("cap")
        rechain(root, 1, lambda r: r["body"].update(cap_usd=0.06))
        with self.assertRaisesRegex(co.Refused, "binding drift"):
            self.reopen(root=root)

    def test_ledger_and_review_tampering_block(self):
        self.transport.replies = ["pass:a", "pass:b"]
        coord = self.new()
        coord.open_wave(1)
        coord.step()
        self.review(coord, "contract")
        coord.step()
        self.review(coord, "pair")
        coord.close()
        seqs = {r["kind"]: r["seq"] for r in records(self.root)}
        root = self.copy("key")
        rechain(root, seqs["review"], lambda r: r["body"].update(key="0" * 64))
        with self.assertRaisesRegex(co.Corrupt, "review binding"):
            self.reopen(root=root)
        for name in ("decision", "ledger"):
            with self.subTest(name):
                root = self.copy(name)
                if name == "decision":  # consistent chain, but the ledger anchors the old head
                    rechain(root, seqs["review"], lambda r: r["body"].update(decision=False))
                else:
                    ledger = json.loads((root / "ledger.json").read_bytes())
                    (root / "ledger.json").write_bytes(co.encode(ledger | dict(spent=0.0)))
                coord = self.reopen(root=root)
                self.assertEqual(coord.summary()["block"], "ledger mismatch")
                for _ in range(2):
                    with self.assertRaisesRegex(co.Blocked, "ledger"):
                        coord.step()
                    coord = self.reopen(coord, root)
        coord = self.reopen()
        (self.root / "ledger.json").write_bytes(b"{}")  # tamper while the writer is open
        with self.assertRaisesRegex(co.Blocked, "ledger mismatch"):
            coord.review("pair", "0" * 64, True, "x")
        self.assertEqual(len(self.transport.requests), 2)

    def test_binding_and_dependency_refusals(self):
        refusals = [(dict(simulation=False), "simulation only"),
                    (dict(namespace=co.launcher.NAMESPACE), "namespace"),
                    (dict(namespace="pilot"), "namespace"),
                    (dict(prompts="0" * 64), "prompt drift"),
                    (dict(rates=[0.003, 0.15, float("inf")]), "rates"),
                    (dict(rates=[0.003, 0.15]), "rates"),
                    (dict(window=dict(start="2026-12-19T00:00:00", end="2026-12-19T01:00:00",
                                      margin_minutes=5)), "window"),
                    (dict(window=dict(start="2026-12-19T00:00:00+00:00",
                                      end="2026-12-21T00:00:00+00:00", margin_minutes=5)), "window"),
                    (dict(window=dict(start="2026-12-19T00:00:00+00:00",
                                      end="2026-12-19T01:00:00+00:00", margin_minutes=0)), "window"),
                    (dict(limits=[4000, 1500]), "limits"),
                    (dict(max_reviews=7), "limits"),
                    (dict(cap_usd=0), "cap"),
                    (dict(cap_usd=float("nan")), "cap"),
                    (dict(prior_cumulative_usd=0.99, cap_usd=0.05), "cap")]
        for over, why in refusals:
            with self.subTest(why=why, over=over):
                with self.assertRaisesRegex(co.Refused, why):
                    self.new(self.tmp / "refused", **over)
                self.assertFalse((self.tmp / "refused").exists())
        with patch.object(co.launcher, "PROMPTS", "0" * 64), self.assertRaisesRegex(co.Refused, "prompt"):
            self.new()
        live = c.ROOT / "sim_inside"
        with self.assertRaisesRegex(co.Refused, "outside the pilot data"):
            co.Coordinator.create(live, binding(), **self.deps)
        self.assertFalse(live.exists())
        client = object.__new__(co.api.DeepSeekClient)
        for change, why in ((dict(transport=client), "fake transport"),
                            (dict(transport=types.MethodType(lambda self, r: r, client)), "fake transport"),
                            (dict(pool=Mock(image=c.IMAGE)), "sandbox image"),
                            (dict(pool=Mock(spec=c.CompilePool, image="swift:latest")), "sandbox image")):
            with self.assertRaisesRegex(co.Refused, why):
                co.Coordinator.create(self.root, binding(), **(self.deps | change))
        with self.assertRaisesRegex(co.Refused, "no journal"):
            self.reopen()
        self.new().close()
        for over in (dict(cap_usd=0.04), dict(model="other"), dict(version="other"),
                     dict(window=binding()["window"] | dict(margin_minutes=6))):
            with self.assertRaisesRegex(co.Refused, "binding drift"):
                self.reopen(**over)
        with patch.object(co.launcher, "verify_archive", side_effect=c.Reject("manifest")):
            with self.assertRaisesRegex(co.Refused, "archive: manifest"):
                self.reopen()
        self.reopen().close()  # a refused open leaves no lock or record behind
        self.assertEqual(kinds(self.root), ["bind"])
        self.assertEqual(self.transport.requests, [])


class SharedPipelineTests(Base):
    """The real shared launcher.evaluate with patched checks, as in the launcher tests."""
    FAKE_EVALUATE = False

    def test_author_and_blind_combinations(self):
        def parse(raw, author=None):
            if raw == "invalid":
                raise c.Reject("invalid JSON")
            return AUTHOR if author is None else BLIND
        co.schema.validate.side_effect = parse
        self.transport.replies = ["A", "B", "archived"]
        co.launcher.archived_replies.return_value = {co.digest("archived")}
        with (patch.object(c, "contract", return_value=AUTHOR),
              patch.object(c, "materialize", side_effect=lambda _, x: (x["body"], "tests", ["flag"])),
              patch.object(c, "views", side_effect=lambda rid, *args: [dict(id=rid), dict(id=rid)]),
              patch.object(c, "screen_pair") as screen, patch.object(c, "run_cases") as run):
            coord = self.new()
            coord.open_wave(1)
            coord.step()
            self.assertEqual(run.call_count, 3)
            self.review(coord, "contract")
            coord = self.reopen(coord)
            coord.step()
            self.review(coord, "pair")
            row = coord.summary()["rows"][0]
            self.assertEqual((row["counts"], row["flags"]), ([3, 4], ["flag", "flag"]))
            self.assertEqual(screen.call_count, 2)
            self.assertEqual(run.call_count, 8)
            outcome = [r for r in records(self.root) if r["kind"] == "outcome"][-1]
            self.assertEqual(outcome["body"]["pair"], [dict(id="sim_ctx_01", source="sim_ctx")] * 2)
            coord.step()
            self.assertEqual(coord.summary()["rows"][1]["status"], "duplicate")
            self.assertEqual(run.call_count, 8)


@unittest.skipUnless((ARCHIVE / "sha256.json").exists(), "local pilot archive")
class ArchiveTests(Base):
    FAKE_EVALUATE = MOCK_ARCHIVE = False  # real pinned archive and real shared evaluate

    def test_saved_02_and_07_stay_blocked(self):
        self.transport.replies = [json.loads((ARCHIVE / f"ctx1214_{n:02}_author_receipt.json")
                                             .read_text())["reply"] for n in (2, 7)]
        coord = self.new()
        self.assertEqual(len(coord.blocked), 8)
        coord.open_wave(1)
        coord.step()
        coord.step()
        rows = coord.summary()["rows"]
        self.assertEqual([r["status"] for r in rows], ["duplicate", "duplicate"])
        self.assertTrue(all(r["reason"] == "duplicate archived reply" for r in rows))
        self.assertFalse((c.ROOT / co.launcher.NAMESPACE).exists())


if __name__ == "__main__":
    unittest.main()
