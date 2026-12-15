"""Durable pilot coordinator for the context redesign. Simulation only.

Transport, clock, sandbox pool, history index and tokenizer are injected. There is no live client,
key access, CLI or dispatch switch here: a binding must say ``simulation: true`` and use a ``sim_``
namespace, and roots inside ``data/synth/round4`` or the real namespace are refused.

State is an append-only, hash-chained journal of one canonical JSON file per record, plus a ledger
snapshot that anchors the chain head. Every record is validated by folding it into a copy of the
current state before it is written, and the whole journal is refolded from disk before each request.
Order per request: reservation (window and ceilings checked) -> window recheck -> dispatch -> one
transport attempt -> raw receipt -> settlement -> local evaluation -> review gates.
A dispatched request without a settled receipt, an invalid receipt, a ledger mismatch or an
infrastructure failure appends a sticky block. A reservation that never reached dispatch is
released on reopen. A corrupt journal cannot be opened.
"""
from __future__ import annotations

import copy
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
import re
import secrets
from pathlib import Path

from data_gen import deepseek_client as api
from data_gen import round4_context_checks as checks
from data_gen import round4_context_launcher as launcher
from data_gen import round4_context_preflight as schema
from data_gen.round4_context_pilot import LIMITS, TOPICS, digest

WAVE, AUTHORS, REVIEWS = 4, 12, 6
TEMPERATURE = (0.55, 0.2)
BINDING = {"namespace", "simulation", "prompts", "model", "version", "rates", "window", "limits",
           "cap_usd", "prior_cumulative_usd", "ceiling_usd", "wave_size", "max_authors", "max_reviews"}
KINDS = {"wave", "reserve", "release", "dispatch", "receipt", "settle", "outcome", "review", "budget"}
RECORD = re.compile(r"(\d{6})\.json")
TMP = re.compile(r"\.(?:\d{6}|ledger)\.[0-9a-f]{16}\.tmp")


class Halt(RuntimeError):
    """Stop advancing. A Blocked request may already have been billed."""


class Refused(Halt):
    """Configuration, binding, lock or caller error. Nothing was written."""


class Corrupt(Halt):
    """The journal cannot be trusted. Every reopen fails the same way."""


class Blocked(Halt):
    """Sticky block recorded in the journal: possible charge or failed reconciliation."""


class Paused(Halt):
    """Safe pause before send. Nothing outstanding."""


class Gate(Halt):
    """A review or wave decision is required before the next request."""


class Terminal(Halt):
    """A recorded pilot stop. No further events are consumed."""


def need(ok, why):
    if not ok:
        raise Corrupt(why)


def refuse(ok, why):
    if not ok:
        raise Refused(why)


def encode(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def prompt_digest():
    return digest([schema.messages(i) for i in range(AUTHORS)])


def parse_utc(text):
    when = dt.datetime.fromisoformat(text)
    if when.utcoffset() != dt.timedelta(0):
        raise ValueError("not UTC")
    return when


def window_open(binding, now):
    """Explicit UTC window with margin, and off-peak by the shared rule. Never a peak fallback."""
    w = binding["window"]
    if not isinstance(now, dt.datetime) or now.utcoffset() != dt.timedelta(0):
        return False
    margin = dt.timedelta(minutes=w["margin_minutes"])
    return (parse_utc(w["start"]) <= now and now + margin < parse_utc(w["end"])
            and api.is_off_peak_utc(now, margin_minutes=w["margin_minutes"])[0])


def charge(rates, hit, miss, comp):
    """Off-peak only, same arithmetic as deepseek_client.estimate_cost_usd with bound rates."""
    return ((hit / 1_000_000.0) * rates[0] + (miss / 1_000_000.0) * rates[1]
            + (comp / 1_000_000.0) * rates[2])


def reserve_usd(rates, prompt, limit):
    return charge(rates, 0, api.max_prompt_tokens_bound(prompt), max(1, int(limit)))


def check_binding(b):
    refuse(isinstance(b, dict) and set(b) == BINDING, "binding fields")
    refuse(b["simulation"] is True, "dispatch disabled: simulation only")
    ns = b["namespace"]
    refuse(isinstance(ns, str) and re.fullmatch(r"sim_[a-z0-9_]{1,48}", ns) is not None
           and ns != launcher.NAMESPACE, "namespace")
    refuse(b["prompts"] == launcher.PROMPTS == prompt_digest(), "prompt drift")
    refuse(all(isinstance(b[k], str) and b[k].strip() for k in ("model", "version")), "model")
    rates = b["rates"]
    refuse(isinstance(rates, list) and len(rates) == 3 and
           all(type(r) is float and math.isfinite(r) and r > 0 for r in rates)
           and rates[0] <= rates[1], "rates")
    w = b["window"]
    try:
        ok = (isinstance(w, dict) and set(w) == {"start", "end", "margin_minutes"}
              and type(w["margin_minutes"]) is int and 5 <= w["margin_minutes"] <= 60)
        start, end = parse_utc(w["start"]), parse_utc(w["end"])
    except (TypeError, ValueError, KeyError):
        ok = False
    refuse(ok and start < end <= start + dt.timedelta(hours=24), "window")
    refuse(b["limits"] == list(LIMITS), "limits")
    nums = [b[k] for k in ("cap_usd", "prior_cumulative_usd", "ceiling_usd")]
    refuse(all(type(x) in (int, float) and math.isfinite(x) and x >= 0 for x in nums)
           and nums[0] > 0 and nums[1] + nums[0] <= nums[2], "cap or ceiling")
    refuse([b["wave_size"], b["max_authors"], b["max_reviews"]] == [WAVE, AUTHORS, REVIEWS], "limits")


def settle_values(binding, request, prompt, limit):
    """Validate one raw receipt. Raises on identity, model, usage, cache split or charge problems."""
    response = request["response"]
    if not (isinstance(response, dict) and set(response) == {"request_id", "model", "reply", "usage"}):
        raise ValueError("receipt shape")
    if response["request_id"] != request["rid"]:
        raise ValueError("request identity")
    if response["model"] != binding["version"]:
        raise ValueError("model version")
    _, hit, miss, comp = api.validate_raw_usage(response["usage"], messages=prompt, max_tokens=limit)
    cost = charge(binding["rates"], hit, miss, comp)
    if not cost <= request["reserve"]:
        raise ValueError("charge exceeds reservation")
    return dict(rid=request["rid"], cost=cost, hit=hit, miss=miss, comp=comp)


def fresh():
    return dict(stage="request", replies=[], author_reply=None, author_ok=False, reply=None,
                rid=None, pairs=[], flags=[], counts=[])


class State:
    """Pure fold over journal records. Any inconsistency raises Corrupt."""

    def __init__(self):
        self.binding = None
        self.seq, self.head = 0, ""
        self.waves = 0
        self.rows = []
        self.cur = fresh()
        self.request = None
        self.spent, self.calls, self.tokens = 0.0, 0, [0, 0, 0]
        self.used = []
        self.history = []
        self.due = self.stop = self.block = ""

    # Derived views of the current slot.
    @property
    def slot(self):
        return len(self.rows)

    @property
    def blind(self):
        return self.cur["author_ok"]

    @property
    def row_id(self):
        return f"{self.binding['namespace']}_{self.slot + 1:02}"

    @property
    def rid(self):
        return f"{self.row_id}_{('author', 'blind')[self.blind]}"

    @property
    def pending(self):
        return self.request["reserve"] if self.request else 0.0

    def author(self):
        return schema.validate(self.cur["author_reply"]) if self.blind else None

    def prompt(self):
        return schema.messages(self.slot, self.author())

    def key(self):
        return digest([self.row_id, *self.cur["replies"]])

    def fits(self, reserve):
        b = self.binding
        exposure = self.spent + self.pending + reserve
        return exposure <= b["cap_usd"] and b["prior_cumulative_usd"] + exposure <= b["ceiling_usd"]

    def snapshot(self):
        return dict(seq=self.seq, head=self.head, calls=self.calls, spent=self.spent,
                    pending=self.pending, tokens=self.tokens, waves=self.waves, rows=len(self.rows),
                    due=self.due, stop=self.stop, block=self.block)

    def apply(self, rec, digest_):
        need(isinstance(rec, dict) and set(rec) == {"seq", "kind", "prev", "body"}, "record shape")
        need(rec["seq"] == self.seq + 1 and rec["prev"] == self.head, "chain")
        kind, body = rec["kind"], rec["body"]
        need(isinstance(body, dict), "record body")
        need(not self.block, "record after block")
        if kind == "bind":
            need(self.seq == 0, "second binding")
            try:
                check_binding(body)
            except Refused as exc:
                raise Corrupt("binding: " + str(exc)) from None
            self.binding = body
        elif kind == "block":
            need(self.binding is not None and set(body) == {"reason"}
                 and isinstance(body["reason"], str) and body["reason"], "block")
            self.block = body["reason"]
        else:
            need(self.binding is not None, "unbound")
            need(not self.stop, "record after stop")
            if self.due:
                need(kind == "stop" and body == {"reason": self.due}, "stop not recorded")
                self.stop = self.due
            else:
                need(kind in KINDS, "unknown or unexpected record " + str(kind))
                getattr(self, "_" + kind)(body)
        self.seq, self.head = rec["seq"], digest_

    def _wave(self, body):
        need(body == {"wave": self.waves + 1} and self.waves < AUTHORS // WAVE
             and self.slot == WAVE * self.waves and self.request is None
             and self.cur["stage"] == "request", "wave boundary")
        self.waves += 1

    def _expect_request(self):
        need(self.cur["stage"] == "request" and self.request is None, "request order")
        need(self.slot < AUTHORS and self.slot // WAVE < self.waves, "wave not open")
        prompt = self.prompt()
        limit = LIMITS[int(self.blind)]
        return prompt, limit, reserve_usd(self.binding["rates"], prompt, limit)

    def _reserve(self, body):
        prompt, limit, reserve = self._expect_request()
        need(self.rid not in self.used, "repeat send")
        need(isinstance(body.get("at"), str) and window_open(self.binding, parse_utc(body["at"])),
             "reservation outside window")
        need(body == dict(rid=self.rid, slot=self.slot, role=("author", "blind")[self.blind],
                          at=body["at"], prompt=prompt, prompt_sha=digest(prompt), max_tokens=limit,
                          reserve=reserve), "reservation binding")
        need(self.fits(reserve), "reservation exceeds ceiling")
        self.request = dict(rid=self.rid, reserve=reserve, dispatched=False, received=False,
                            response=None)

    def _release(self, body):
        r = self.request
        need(r and not r["dispatched"] and set(body) == {"rid", "reason"} and body["rid"] == r["rid"]
             and isinstance(body["reason"], str) and body["reason"], "release")
        self.request = None

    def _dispatch(self, body):
        r = self.request
        need(r and not r["dispatched"] and set(body) == {"rid", "at"} and body["rid"] == r["rid"]
             and isinstance(body["at"], str) and window_open(self.binding, parse_utc(body["at"])),
             "dispatch")
        r["dispatched"] = True
        self.used.append(r["rid"])

    def _receipt(self, body):
        r = self.request
        need(r and r["dispatched"] and not r["received"] and set(body) == {"rid", "response"}
             and body["rid"] == r["rid"], "receipt")
        r.update(received=True, response=body["response"])

    def _settle(self, body):
        r = self.request
        need(r and r["received"], "settle before receipt")
        try:
            expected = settle_values(self.binding, r, self.prompt(), LIMITS[int(self.blind)])
        except (ValueError, api.InvalidUsageError) as exc:
            raise Corrupt("settled an invalid receipt: " + str(exc)) from None
        need(body == expected, "settlement mismatch")
        reply = r["response"]["reply"]
        self.spent += body["cost"]
        self.calls += 1
        self.tokens = [t + body[k] for t, k in zip(self.tokens, ("hit", "miss", "comp"))]
        self.cur["replies"].append(digest(reply))
        self.cur.update(reply=reply, rid=r["rid"], stage="evaluate")
        if not self.blind:
            self.cur["author_reply"] = reply
        self.request = None

    def _outcome(self, body):
        cur = self.cur
        need(cur["stage"] == "evaluate" and set(body) == {"rid", "reply", "status", "reason",
             "flags", "count", "pair"} and body["rid"] == cur["rid"]
             and body["reply"] == cur["replies"][-1], "outcome binding")
        status, reason = body["status"], body["reason"]
        if status == "pass":
            need(reason == "" and isinstance(body["flags"], list) and type(body["count"]) is int
                 and 3 <= body["count"] <= 6 and isinstance(body["pair"], list)
                 and len(body["pair"]) == 2, "pass outcome")
            cur["pairs"].append(body["pair"])
            cur["flags"].extend(body["flags"])
            cur["counts"].append(body["count"])
            cur["stage"] = "pair" if self.blind else "contract"
        else:
            need(status in ("rejected", "duplicate") and isinstance(reason, str) and reason
                 and (status == "duplicate") == reason.startswith("duplicate ")
                 and body["flags"] == [] and body["count"] is None and body["pair"] is None,
                 "failed outcome")
            self._complete(status, reason)

    def _review(self, body):
        stage = self.cur["stage"]
        need(stage in ("contract", "pair") and set(body) == {"stage", "key", "decision", "reason"}
             and body["stage"] == stage and body["key"] == self.key()
             and type(body["decision"]) is bool and isinstance(body["reason"], str)
             and body["reason"].strip(), "review binding")
        if stage == "contract":
            if body["decision"]:
                self.cur.update(author_ok=True, stage="request")
            else:
                self._complete("rejected", "contract review")
        else:
            self.history.append([self.row_id, self.cur["pairs"][0] + self.cur["pairs"][1]])
            self._complete("review", "", accepted=body["decision"])

    def _budget(self, body):
        _, _, reserve = self._expect_request()
        need(body == dict(slot=self.slot, role=("author", "blind")[self.blind], reserve=reserve)
             and not self.fits(reserve), "budget stop")
        self._complete("budget", "insufficient reserve")

    def _complete(self, status, reason, accepted=None):
        row = dict(id=self.row_id, topic=TOPICS[self.slot % len(TOPICS)], status=status)
        if reason:
            row["reason"] = reason
        if status == "review":
            row.update(pair=True, accepted=accepted, flags=self.cur["flags"], counts=self.cur["counts"])
        self.rows.append(row)
        self.cur = fresh()
        self.due = launcher.pilot_stop(self.rows)


def _fsync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_new(path, data):
    """Crash-safe create: temp file, fsync, hard link without overwrite, directory fsync."""
    tmp = path.with_name(f".{path.stem}.{secrets.token_hex(8)}.tmp")
    with tmp.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink()
    _fsync_dir(path.parent)


def load(root):
    """Read and fold the whole journal. Returns the state and the snapshot before the last record."""
    journal = root / "journal"
    for name in os.listdir(root):
        need(name in ("lock", "ledger.json", "journal") or TMP.fullmatch(name), "foreign file " + name)
    seqs = []
    for name in os.listdir(journal):
        if TMP.fullmatch(name):
            continue  # never committed, so nothing after it happened
        m = RECORD.fullmatch(name)
        need(m is not None, "foreign journal file " + name)
        seqs.append(int(m[1]))
    seqs.sort()
    need(seqs == list(range(1, len(seqs) + 1)) and seqs, "journal gap or empty")
    state, prev = State(), None
    for seq in seqs:
        data = (journal / f"{seq:06}.json").read_bytes()
        prev = state.snapshot() if state.seq else None
        try:
            rec = json.loads(data)
            need(encode(rec) == data, "noncanonical record")
            need(rec.get("seq") == seq, "record number")
            state.apply(rec, sha(data))
        except Corrupt as exc:
            raise Corrupt(f"record {seq}: {exc}") from None
        except Exception as exc:  # malformed content anywhere in the fold
            raise Corrupt(f"record {seq}: {type(exc).__name__}: {exc}") from None
    return state, prev


class Coordinator:
    """One writer per root. Use ``create`` for a fresh root and ``open`` for a verified reopen."""

    def __init__(self, root, *, transport, clock, pool, index, tokenizer, fault=None):
        root = Path(root)
        resolved = root.resolve()
        live = checks.ROOT.resolve()
        refuse(resolved != live and live not in resolved.parents
               and launcher.NAMESPACE not in resolved.parts, "simulation root must be outside the pilot data")
        refuse(callable(transport) and not isinstance(transport, api.DeepSeekClient)
               and not isinstance(getattr(transport, "__self__", None), api.DeepSeekClient),
               "fake transport only")
        refuse(callable(clock), "clock")
        refuse(isinstance(pool, checks.CompilePool) and pool.image == checks.IMAGE, "sandbox image")
        self.root, self.transport, self.clock = root, transport, clock
        self.pool, self.index, self.tokenizer = pool, index, tokenizer
        self.fault = fault or (lambda point: None)
        self.state = None
        self._lock = None

    # Construction ---------------------------------------------------------------------------
    @classmethod
    def create(cls, root, binding, **deps):
        check_binding(binding)
        self = cls(root, **deps)
        if self.root.exists():
            refuse(self.root.is_dir() and not any(self.root.iterdir()), "prior state")
        else:
            self.root.mkdir()
        self._acquire()
        try:
            self._archive()
            try:
                (self.root / "journal").mkdir()
            except FileExistsError:
                raise Refused("prior state") from None
            self.state = State()
            self._append("bind", binding)
        except BaseException:
            self.close()
            raise
        return self

    @classmethod
    def open(cls, root, binding, **deps):
        check_binding(binding)
        self = cls(root, **deps)
        refuse((self.root / "journal").is_dir(), "no journal")
        self._acquire()
        try:
            self._archive()
            self.state, prev = load(self.root)
            refuse(self.state.binding == binding, "binding drift")
            self._reconcile(prev)
            self._recover()
            if not self.state.block:
                for rid, views in self.state.history:
                    self._index_views(rid, views)
        except BaseException:
            self.close()
            raise
        return self

    def close(self):
        if self._lock is not None:
            fcntl.flock(self._lock, fcntl.LOCK_UN)
            self._lock.close()
            self._lock = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _acquire(self):
        lock = (self.root / "lock").open("a")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            lock.close()
            raise Refused("second writer") from None
        self._lock = lock

    def _archive(self):
        try:
            launcher.verify_archive()
            checks.require(not (checks.ROOT / launcher.NAMESPACE).exists(), "live namespace used")
            self.blocked = launcher.archived_replies()
        except checks.Reject as exc:
            raise Refused("archive: " + str(exc)) from None

    # Persistence ----------------------------------------------------------------------------
    def _append(self, kind, body):
        rec = dict(seq=self.state.seq + 1, kind=kind, prev=self.state.head, body=body)
        data = encode(rec)
        trial = copy.deepcopy(self.state)
        trial.apply(rec, sha(data))  # validate before anything reaches disk
        _write_new(self.root / "journal" / f"{rec['seq']:06}.json", data)
        self.state = trial
        self._write_ledger()
        if trial.due and not trial.stop and not trial.block:
            self._append("stop", {"reason": trial.due})

    def _write_ledger(self):
        path = self.root / "ledger.json"
        tmp = path.with_name(f".ledger.{secrets.token_hex(8)}.tmp")
        with tmp.open("xb") as f:
            f.write(encode(self.state.snapshot()))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        _fsync_dir(self.root)

    def _read_ledger(self):
        try:
            return json.loads((self.root / "ledger.json").read_bytes())
        except FileNotFoundError:
            return None
        except ValueError:
            return "unreadable"

    def _block(self, reason):
        if not self.state.block:
            self._append("block", {"reason": reason})
        else:
            self._write_ledger()
        raise Blocked(self.state.block)

    def _reconcile(self, prev):
        ledger = self._read_ledger()
        if ledger == self.state.snapshot():
            return
        if ledger == prev:  # crash between a record and its ledger refresh
            self._write_ledger()
            return
        if not self.state.block:
            self._append("block", {"reason": "ledger mismatch"})
        else:
            self._write_ledger()

    def _recover(self):
        s = self.state
        if s.block or s.stop:
            return
        r = s.request
        if r and r["dispatched"] and not r["received"]:
            self._append("block", {"reason": "uncertain send " + r["rid"]})
        elif r and r["received"]:
            try:
                self._settle()
            except Blocked:
                pass
        elif r:
            self._append("release", dict(rid=r["rid"], reason="restart before send"))
        s = self.state
        if s.due and not s.stop and not s.block:
            self._append("stop", {"reason": s.due})

    def _verify(self):
        """Refold the journal from disk and reconcile the ledger before any decision."""
        refuse(self._lock is not None, "closed writer")
        state, _ = load(self.root)
        if (state.seq, state.head) != (self.state.seq, self.state.head):
            self.state = state
            self._block("journal changed outside this writer")
        self.state = state
        if self._read_ledger() != state.snapshot():
            self._block("ledger mismatch")
        s = self.state
        if s.block:
            raise Blocked(s.block)
        if s.stop:
            raise Terminal(s.stop)

    # Operations -----------------------------------------------------------------------------
    def open_wave(self, wave):
        self._verify()
        s = self.state
        refuse(s.cur["stage"] == "request" and s.request is None, "slot in progress")
        refuse(wave == s.waves + 1 and s.slot == WAVE * s.waves, "wave boundary")
        self._append("wave", {"wave": wave})
        return self.summary()

    def pending_review(self):
        s = self.state
        if s.cur["stage"] not in ("contract", "pair"):
            return None
        return dict(stage=s.cur["stage"], row=s.row_id, key=s.key(), replies=list(s.cur["replies"]))

    def _index_views(self, rid, views):
        try:
            for view in views:
                self.index.add_record(view, label=rid)
        except Exception as exc:
            self._block(f"history failure {rid}: {type(exc).__name__}")

    def review(self, stage, key, decision, reason):
        """Explicit contract approval before the blind request; pair review before credit."""
        self._verify()
        s = self.state
        refuse(stage in ("contract", "pair") and stage == s.cur["stage"], "no such review pending")
        refuse(key == s.key(), "review key")
        refuse(type(decision) is bool and isinstance(reason, str) and reason.strip(), "review decision")
        self._append("review", dict(stage=stage, key=key, decision=decision, reason=reason))
        if stage == "pair":
            self._index_views(*self.state.history[-1])
        return self.summary()

    def step(self):
        """Advance by one request or one local evaluation. Raises a Halt instead of guessing."""
        self._verify()
        s = self.state
        refuse(s.request is None, "interrupted request: reopen to recover")
        if s.cur["stage"] == "evaluate":
            return self._evaluate()
        if s.cur["stage"] in ("contract", "pair"):
            raise Gate(s.cur["stage"] + " review pending")
        if s.slot // WAVE >= s.waves:
            raise Gate(f"wave {s.waves + 1} not opened")
        return self._request()

    def _request(self):
        s = self.state
        now = self.clock()
        if not window_open(s.binding, now):
            raise Paused("outside the bound off-peak window")
        prompt, limit, reserve = s._expect_request()
        role = ("author", "blind")[s.blind]
        if not s.fits(reserve):
            self._append("budget", dict(slot=s.slot, role=role, reserve=reserve))
            raise Terminal(self.state.stop)
        rid = s.rid
        self._append("reserve", dict(rid=rid, slot=s.slot, role=role, at=now.isoformat(), prompt=prompt,
                                     prompt_sha=digest(prompt), max_tokens=limit, reserve=reserve))
        self.fault("reserved")
        now = self.clock()
        if not window_open(self.state.binding, now):
            self._append("release", dict(rid=rid, reason="window closed before send"))
            raise Paused("window closed before send")
        self._append("dispatch", dict(rid=rid, at=now.isoformat()))
        self.fault("dispatched")
        request = dict(request_id=rid, model=self.state.binding["model"], messages=copy.deepcopy(prompt),
                       max_tokens=limit, temperature=TEMPERATURE[role == "blind"], thinking=False)
        # Dispatch and ledger fsync can span the cutoff. Never release a durable dispatch.
        if not window_open(self.state.binding, self.clock()):
            self._block(f"window closed after dispatch record {rid}")
        try:
            response = self.transport(request)  # exactly one attempt
        except BaseException as exc:
            self._block(f"ambiguous send {rid}: {type(exc).__name__}")
        self.fault("returned")
        try:
            encode(response)
        except (TypeError, ValueError):
            response = {"unserializable": repr(response)[:4000]}
        self._append("receipt", dict(rid=rid, response=response))
        self.fault("receipt")
        self._settle()
        self.fault("settled")
        return self._evaluate()

    def _settle(self):
        s = self.state
        try:
            body = settle_values(s.binding, s.request, s.prompt(), LIMITS[int(s.blind)])
        except (ValueError, api.InvalidUsageError) as exc:
            self._block(f"invalid receipt {s.request['rid']}: {exc}")
        self._append("settle", body)

    def _evaluate(self):
        s = self.state
        author = s.author()
        try:
            response, flags, pair = launcher.evaluate(
                s.cur["reply"], s.row_id, author, self.blocked, self.pool, self.index, self.tokenizer,
                source=s.binding["namespace"])
        except checks.Reject as exc:
            reason = str(exc)
            status = "duplicate" if reason.startswith("duplicate ") else "rejected"
            body = dict(status=status, reason=reason, flags=[], count=None, pair=None)
        except Exception as exc:  # sandbox, compiler or index infrastructure
            self._block(f"infrastructure failure {s.cur['rid']}: {type(exc).__name__}")
        else:
            body = dict(status="pass", reason="", flags=list(flags), count=len(response["cases"]),
                        pair=pair)
        self._append("outcome", dict(body, rid=s.cur["rid"], reply=s.cur["replies"][-1]))
        return self.summary()

    def summary(self):
        s = self.state
        return dict(namespace=s.binding["namespace"], seq=s.seq, rows=copy.deepcopy(s.rows),
                    stage=s.cur["stage"], slot=s.slot, waves=s.waves, calls=s.calls, spent=s.spent,
                    pending=s.pending, tokens=list(s.tokens), stop=s.stop, block=s.block)
