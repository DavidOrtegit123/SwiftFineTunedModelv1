"""Single-attempt transport adapter for the context pilot coordinator. Simulation only.

The adapter is the coordinator's injected ``transport``. It holds no client, key, header, URL or
socket: the byte-level ``exchange`` and the UTC ``clock`` are injected, and an exchange that is a
``DeepSeekClient`` or one of its bound methods is refused. Accounting, dispatch durability and
recovery stay in the coordinator.

Per call, in order:
1. Bind the outgoing request to the durable journal: the last two records must be the ``reserve``
   and ``dispatch`` of this local request ID, under the same simulation binding, with nothing
   received. Local ID, role, ordered messages, model, token bound, temperature and disabled
   thinking must match the reservation exactly. Any drift raises ``Drift`` before the exchange.
2. Serialize the chat payload exactly as the shared client does.
3. Recheck the bound window with its margin on the adapter's own clock. A closed window raises
   ``WindowClosed`` before the exchange.
4. Make exactly one exchange. No retry, redirect following, fallback or secondary ledger. An
   exception from the exchange raises ``TimedOut`` or ``LostResponse``; the coordinator records a
   sticky block and keeps the reservation pending.
5. Map the result. A well-formed 200 envelope becomes the coordinator's exact receipt
   ``{request_id, model, reply, usage}`` with the local ID, the observed model, the unmodified
   assistant text and the raw usage; the coordinator validates and settles it, so billed but
   malformed candidate text is charged and then rejected locally. Anything else (redirect, rate
   limit, server or client error, unparseable body, malformed envelope, missing model or usage)
   becomes an evidence receipt that the coordinator saves and blocks on. Missing fields are never
   filled from expectations. Headers are never seen, and suspected credential echoes are withheld.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from pathlib import Path

from data_gen import deepseek_client as api
from data_gen import round4_context_coordinator as co

REQUEST = frozenset({"request_id", "model", "messages", "max_tokens", "temperature", "thinking"})
SECRET = re.compile(r"(?i)\bbearer\s+\S+|\bsk-[a-z0-9_\-]{8,}")


class TransportError(RuntimeError):
    """Base adapter failure. The coordinator records only the class name in its block reason."""


class NotSent(TransportError):
    """A check failed before the exchange. Nothing left the adapter."""


class Drift(NotSent):
    """The outgoing request does not match the durable reservation and binding."""


class WindowClosed(NotSent):
    """The bound window, with its margin, closed before the exchange."""


class SendFailed(TransportError):
    """The single exchange raised. The charge is uncertain."""


class TimedOut(SendFailed):
    """The exchange timed out after the payload may have been sent."""


class LostResponse(SendFailed):
    """The exchange failed without a usable response."""


@dataclasses.dataclass(frozen=True)
class Exchanged:
    """What one exchange returns: an HTTP status and the raw body. Headers are not carried."""

    status: int
    body: bytes


def serialize(request):
    """Chat payload bytes, built exactly as ``DeepSeekClient.chat`` builds them."""
    payload = {
        "model": request["model"],
        "messages": request["messages"],
        "temperature": request["temperature"],
        "max_tokens": request["max_tokens"],
        "thinking": {"type": "enabled" if request["thinking"] else "disabled"},
    }
    return json.dumps(payload).encode("utf-8")


def _drift(ok, why):
    if not ok:
        raise Drift(why)


def _no_constants(name):
    raise ValueError("non-finite JSON constant " + name)


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON field")
    return obj


def _contains_secret(value):
    if isinstance(value, dict):
        return any(SECRET.search(k) or _contains_secret(v) for k, v in value.items())
    if isinstance(value, list):
        return any(map(_contains_secret, value))
    return isinstance(value, str) and bool(SECRET.search(value))


def envelope_problem(payload):
    """Return why a parsed 200 body is not a usable chat completion, or ``""``."""
    if not isinstance(payload, dict):
        return "envelope not an object"
    if not (isinstance(payload.get("id"), str) and payload["id"]):
        return "provider id missing"
    if not (isinstance(payload.get("model"), str) and payload["model"]):
        return "model missing"
    if "usage" not in payload:
        return "usage missing"
    choices = payload.get("choices")
    if not (isinstance(choices, list) and len(choices) == 1 and isinstance(choices[0], dict)):
        return "choices"
    message = choices[0].get("message")
    if not (isinstance(message, dict) and message.get("role") == "assistant"):
        return "message"
    if not isinstance(message.get("content"), str):
        return "content not text"
    if message.get("reasoning_content") not in (None, ""):
        return "thinking output"
    if message.get("tool_calls"):
        return "tool calls"
    return ""


def evidence(rid, reason, status=None, body=None, payload=None):
    """Invalid-envelope receipt. Its shape never settles, so the coordinator saves it and blocks."""
    out = {"request_id": rid, "invalid_envelope": reason, "status": status}
    if isinstance(body, bytes):
        out.update(body_bytes=len(body), body_sha256=hashlib.sha256(body).hexdigest())
    if isinstance(payload, dict):
        out["provider"] = {k: payload[k] for k in ("id", "model", "usage") if k in payload}
    return out


def receipt(rid, result):
    """Map one exchange result to a coordinator receipt. Never raises."""
    if not isinstance(result, Exchanged):
        return evidence(rid, "exchange result " + type(result).__name__)
    status, body = result.status, result.body
    if type(status) is not int or not isinstance(body, bytes):
        return evidence(rid, "exchange result fields")
    if status != 200:
        kind = ("redirect not followed" if 300 <= status < 400 else "rate limited" if status == 429
                else "server error" if 500 <= status < 600 else "client error" if 400 <= status < 500
                else "unexpected status")
        return evidence(rid, kind, status, body)
    try:
        payload = json.loads(body.decode("utf-8"), parse_constant=_no_constants,
                             object_pairs_hook=_unique_object)
        # Only retain decoded, unambiguous fields that the journal can round-trip.
        co.encode(payload)
        if _contains_secret(payload):
            return evidence(rid, "possible credential echo", status, body)
    except (ValueError, RecursionError):
        return evidence(rid, "body not JSON", status, body)
    problem = envelope_problem(payload)
    if problem:
        return evidence(rid, problem, status, body, payload)
    return dict(request_id=rid, model=payload["model"],
                reply=payload["choices"][0]["message"]["content"], usage=payload["usage"])


class Transport:
    """One adapter per coordinator root and binding. Callable as the coordinator's transport."""

    def __init__(self, root, binding, *, exchange, clock, timeout_s=120):
        co.check_binding(binding)
        root = Path(root)
        resolved, live = root.resolve(), co.checks.ROOT.resolve()
        co.refuse(resolved != live and live not in resolved.parents
                  and co.launcher.NAMESPACE not in resolved.parts,
                  "simulation root must be outside the pilot data")
        co.refuse(callable(exchange) and not isinstance(exchange, api.DeepSeekClient)
                  and not isinstance(getattr(exchange, "__self__", None), api.DeepSeekClient),
                  "fake exchange only")
        co.refuse(callable(clock), "clock")
        # An exchange that cannot outlast the margin cannot spill past the window or into peak.
        co.refuse(type(timeout_s) in (int, float) and 0 < timeout_s
                  <= 60 * binding["window"]["margin_minutes"], "timeout must fit inside the margin")
        self.root, self.binding = root, copy_json(binding)
        self.exchange, self.clock, self.timeout_s = exchange, clock, timeout_s
        self.sent = []  # local IDs this object has exchanged; defense in depth only

    def expected(self, rid):
        """Fold the journal and return the durable reservation this request must match."""
        try:
            state, _ = co.load(self.root)
        except co.Halt as exc:
            raise Drift("journal: " + str(exc)) from None
        _drift(state.binding == self.binding, "binding")
        _drift(not state.block and not state.stop, "halted journal")
        r = state.request
        _drift(r is not None and r["dispatched"] and not r["received"] and r["rid"] == rid
               and state.rid == rid, "no dispatch pending for " + str(rid))
        journal = self.root / "journal"
        last = [json.loads((journal / f"{seq:06}.json").read_bytes())
                for seq in (state.seq - 1, state.seq)]
        _drift([x["kind"] for x in last] == ["reserve", "dispatch"]
               and last[0]["body"]["rid"] == last[1]["body"]["rid"] == rid, "reserve and dispatch")
        reserve = last[0]["body"]
        role = ("author", "blind")[state.blind]
        _drift(reserve["role"] == role and rid.endswith("_" + role), "role")
        _drift(co.encode(reserve["prompt"]) == co.encode(state.prompt()), "reserved prompt")
        _drift(reserve["max_tokens"] == co.LIMITS[int(state.blind)], "reserved token bound")
        return reserve, role

    def check(self, request):
        """Raise ``Drift`` unless the request is exactly the reserved one. Returns the local ID."""
        _drift(isinstance(request, dict) and set(request) == REQUEST, "request fields")
        rid = request["request_id"]
        _drift(isinstance(rid, str) and rid not in self.sent, "repeat or invalid request id")
        reserve, role = self.expected(rid)
        messages = request["messages"]
        _drift(isinstance(messages, list) and co.encode(messages) == co.encode(reserve["prompt"])
               and co.digest(messages) == reserve["prompt_sha"], "messages")
        _drift(type(request["model"]) is str and request["model"] == self.binding["model"], "model")
        _drift(type(request["max_tokens"]) is int and request["max_tokens"] == reserve["max_tokens"],
               "token bound")
        _drift(type(request["temperature"]) is float
               and request["temperature"] == co.TEMPERATURE[role == "blind"], "temperature")
        _drift(request["thinking"] is False, "thinking")
        return rid

    def __call__(self, request):
        rid = self.check(request)
        payload = serialize(request)
        if not co.window_open(self.binding, self.clock()):
            raise WindowClosed(rid)
        self.sent.append(rid)
        try:
            result = self.exchange(payload, timeout=self.timeout_s)  # exactly one attempt
        except TimeoutError:
            raise TimedOut(rid) from None
        except Exception as exc:
            raise LostResponse(f"{rid}: {type(exc).__name__}") from None
        return receipt(rid, result)


def copy_json(obj):
    return json.loads(co.encode(obj))
