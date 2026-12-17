"""Minimal OpenRouter chat client for the calibrated tier's cross-family gate (one pinned model, hard cap).

Same call shape as `DeepSeekClient.chat`, so synthesis code can treat both alike. Differences on purpose:

* **One pinned model and provider order.** A request for another model is refused. Routing uses the given provider
  order with fallbacks off and `data_collection: deny`. A response naming another model or provider stops the run.
* **Charge conservatively, then stop when unsure.** Each call reserves its worst case (byte-bound prompt tokens at the
  given input price plus `max_tokens` at the output price) before sending. A success charges the larger of the
  reported `usage.cost` and the cost computed from reported tokens. Missing or non-finite usage, a charge above the
  reservation, a transport failure after sending, or an HTTP error not known to be nonbilling (anything outside
  `NONBILLING_HTTP`, such as a 408, 5xx or gateway timeout) charges the full reservation and raises
  `InvalidUsageError`, which stops a run. Only a nonbilling 429 is retried.
* **Finite numbers only.** Prices, budgets, saved state and reported costs must be finite, nonnegative and not
  boolean, so a NaN can never poison the ledger or the cap comparisons.
* **Optional pinned precision** (`quantizations`, for example `("bf16",)`), sent as a provider filter.
* **Optional pinned reasoning setting** (for example `{"effort": "low", "exclude": True}`), sent on every request.
* **The key stays in the Keychain** (`openrouter-api-key`, or `OPENROUTER_API_KEY`). It is read on the first call,
  sent only in the Authorization header and never written to state, logs or exceptions.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

from data_gen.deepseek_client import BudgetExceededError, InvalidUsageError, max_prompt_tokens_bound

API_URL = "https://openrouter.ai/api/v1/chat/completions"
# Rejected before any provider generates: no charge. 429 alone is retried. Every other status is uncertain.
NONBILLING_HTTP = (400, 401, 402, 403, 404, 429)
RETRY_HTTP = (429,)
REASONING_EFFORTS = ("minimal", "low", "medium", "high")
Transport = Callable[[str, dict, bytes, float], tuple[int, bytes]]


def _finite(x, *, positive: bool = False) -> bool:
    """A real int or float (not bool), finite, >= 0 (> 0 when `positive`)."""
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        return False
    return x > 0 if positive else x >= 0


def _error_body(raw: bytes, key: str | None, limit: int = 500) -> str:
    """The start of an error response for the ledger, with the key masked should a server ever echo it."""
    text = (raw or b"")[:limit * 2].decode("utf-8", "replace")
    if key:
        text = text.replace(key, "[key]")
    return text[:limit]


def check_reasoning(reasoning: dict | None) -> dict | None:
    if reasoning is None:
        return None
    if (not isinstance(reasoning, dict) or set(reasoning) - {"effort", "exclude"}
            or reasoning.get("effort") not in REASONING_EFFORTS or type(reasoning.get("exclude", False)) is not bool):
        raise ValueError(f"reasoning must be {{'effort': one of {REASONING_EFFORTS}, 'exclude': bool}}")
    return dict(reasoning)


def load_openrouter_key() -> str:
    env_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if env_key:
        return env_key
    p = subprocess.run(["security", "find-generic-password", "-s", "openrouter-api-key", "-w"],
                       capture_output=True, text=True)
    if p.returncode != 0 or not p.stdout.strip():
        raise RuntimeError("Could not read 'openrouter-api-key' from macOS Keychain (and OPENROUTER_API_KEY is unset).")
    return p.stdout.strip()


def urllib_transport(url: str, headers: dict, body: bytes, timeout: float) -> tuple[int, bytes]:
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


class OpenRouterClient:
    def __init__(self, *, model: str, price_in_per_m: float, price_out_per_m: float, max_budget_usd: float,
                 provider_order: tuple[str, ...], budget_state_path: Path | str, call_log_path: Path | str,
                 transport: Transport | None = None, key_loader: Callable[[], str] = load_openrouter_key,
                 timeout_s: float = 120.0, sleep: Callable[[float], None] = time.sleep,
                 reasoning: dict | None = None, quantizations: tuple[str, ...] | None = None):
        if not model or not provider_order:
            raise ValueError("a pinned model and a non-empty provider order are required")
        if not (_finite(price_in_per_m, positive=True) and _finite(price_out_per_m, positive=True)
                and _finite(max_budget_usd)):
            raise ValueError("prices must be finite and positive, the budget finite and nonnegative")
        self.reasoning = check_reasoning(reasoning)
        if quantizations is not None and (isinstance(quantizations, str) or not quantizations
                                          or not all(isinstance(q, str) and q for q in quantizations)):
            raise ValueError("quantizations must be a non-empty tuple of names")
        self.quantizations = None if quantizations is None else list(quantizations)
        self.model, self.provider_order = model, tuple(provider_order)
        self.price_in, self.price_out = float(price_in_per_m), float(price_out_per_m)
        self.max_budget_usd = float(max_budget_usd)
        self.budget_state_path, self.call_log_path = Path(budget_state_path), Path(call_log_path)
        self._transport = transport or urllib_transport
        self._key_loader, self._key = key_loader, None
        self.timeout_s, self._sleep = timeout_s, sleep
        self._lock = threading.Lock()
        self.usd_spent = 0.0
        self.calls = 0
        self.reserved = 0.0
        if self.budget_state_path.exists():
            state = json.loads(self.budget_state_path.read_text(encoding="utf-8"))
            if state.get("model") != model:
                raise ValueError("existing OpenRouter budget state belongs to another model")
            spent, calls = state.get("usd_spent"), state.get("calls")
            if not _finite(spent) or type(calls) is not int or calls < 0:
                raise ValueError("existing OpenRouter budget state has a non-finite spend or bad call count")
            self.usd_spent, self.calls = float(spent), calls

    # ------------------------------------------------------------------ budget

    def _cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (prompt_tokens * self.price_in + completion_tokens * self.price_out) / 1e6

    def worst_case_usd(self, messages: list[dict], max_tokens: int) -> float:
        return self._cost(max_prompt_tokens_bound(messages), int(max_tokens))

    def remaining_budget_usd(self) -> float:
        with self._lock:
            return self.max_budget_usd - self.usd_spent - self.reserved

    def summary(self) -> dict:
        return {"model": self.model, "provider_order": list(self.provider_order), "calls": self.calls,
                "usd_spent": round(self.usd_spent, 9), "max_budget_usd": self.max_budget_usd,
                "price_in_per_m": self.price_in, "price_out_per_m": self.price_out, "reasoning": self.reasoning,
                "quantizations": self.quantizations}

    def _persist_locked(self) -> None:
        self.budget_state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.budget_state_path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(self.summary(), f, indent=1, sort_keys=True)
        os.replace(tmp, self.budget_state_path)

    def _log_locked(self, entry: dict) -> None:
        self.call_log_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.call_log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, sort_keys=True) + "\n")

    def _charge(self, usd: float, entry: dict) -> None:
        with self._lock:
            self.usd_spent += usd
            self.calls += 1
            self._persist_locked()
            self._log_locked({**entry, "charged_usd": round(usd, 9),
                              "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat()})

    # ------------------------------------------------------------------ call

    def chat(self, *, model: str, messages: list[dict], max_tokens: int, temperature: float, role: str = "cross",
             seed_id: str | None = None, root_id: str | None = None, retries: int = 1) -> tuple[str, dict]:
        if model != self.model:
            raise InvalidUsageError(f"OpenRouter client is pinned to {self.model!r}, not {model!r}")
        if type(max_tokens) is not int or max_tokens < 1:
            raise InvalidUsageError(f"max_tokens must be a positive int, not {max_tokens!r}")
        reserve = self.worst_case_usd(messages, max_tokens)
        if not _finite(reserve):
            raise InvalidUsageError("non-finite reservation")
        with self._lock:
            if self.usd_spent + self.reserved + reserve > self.max_budget_usd + 1e-12:
                raise BudgetExceededError(
                    f"OpenRouter cap ${self.max_budget_usd:.4f}: spent ${self.usd_spent:.6f}, "
                    f"reserved ${self.reserved:.6f}, need ${reserve:.6f}")
            self.reserved += reserve
        base = {"model": model, "role": role, "seed_id": seed_id, "root_id": root_id,
                "reserved_usd": round(reserve, 9)}
        try:
            if self._key is None:
                self._key = self._key_loader()
            request = {
                "model": model, "messages": messages, "max_tokens": int(max_tokens), "temperature": temperature,
                "usage": {"include": True},
                "provider": {"order": list(self.provider_order), "allow_fallbacks": False,
                             "data_collection": "deny"},
            }
            if self.quantizations is not None:
                request["provider"]["quantizations"] = list(self.quantizations)
            if self.reasoning is not None:
                request["reasoning"] = dict(self.reasoning)
            body = json.dumps(request).encode("utf-8")
            headers = {"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"}
            for attempt in range(max(1, retries)):
                try:
                    status, raw = self._transport(API_URL, headers, body, self.timeout_s)
                except Exception as e:  # noqa: BLE001 - sent or not, the charge is unknown
                    self._charge(reserve, {**base, "status": "exception", "charge_uncertain": True,
                                           "error": type(e).__name__})
                    raise InvalidUsageError(f"OpenRouter transport failed after sending ({type(e).__name__}); "
                                            f"charged the reservation") from None
                if status != 200:
                    if status not in NONBILLING_HTTP:  # may have reached a provider: assume the worst and stop
                        self._charge(reserve, {**base, "status": f"http_{status}", "charge_uncertain": True,
                                               "attempt": attempt + 1, "error_body": _error_body(raw, self._key)})
                        raise InvalidUsageError(f"OpenRouter HTTP {status}: charge uncertain; charged the "
                                                f"reservation")
                    self._charge(0.0, {**base, "status": f"http_{status}", "attempt": attempt + 1,
                                       "error_body": _error_body(raw, self._key)})
                    if status in RETRY_HTTP and attempt + 1 < max(1, retries):
                        self._sleep(min(30, 2 ** (attempt + 1)))
                        continue
                    raise RuntimeError(f"OpenRouter HTTP {status}")
                return self._accept(raw, reserve, base, attempt + 1)
            raise RuntimeError("OpenRouter request not sent")
        finally:
            with self._lock:
                self.reserved -= reserve

    def _accept(self, raw: bytes, reserve: float, base: dict, attempt: int) -> tuple[str, dict]:
        try:
            payload = json.loads(raw.decode("utf-8"))
            content = payload["choices"][0]["message"].get("content") or ""
            usage = payload["usage"]
            pt, ct = usage["prompt_tokens"], usage["completion_tokens"]
            reported = usage.get("cost")
            if type(pt) is not int or type(ct) is not int or pt < 0 or ct < 0 or not _finite(reported):
                raise ValueError("usage fields")
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            self._charge(reserve, {**base, "status": "invalid_usage", "charge_uncertain": True, "attempt": attempt})
            raise InvalidUsageError("OpenRouter response without valid usage; charged the reservation") from None
        charge = max(float(reported), self._cost(pt, ct))
        entry = {**base, "status": "ok", "attempt": attempt, "prompt_tokens": pt, "completion_tokens": ct,
                 "reported_cost_usd": float(reported), "response_model": payload.get("model"),
                 "provider": payload.get("provider")}
        problem = None
        if payload.get("model") != self.model:
            problem = f"response model {payload.get('model')!r} differs from the pinned model"
        elif payload.get("provider") not in self.provider_order:
            problem = f"response provider {payload.get('provider')!r} is outside the pinned order"
        elif charge > reserve + 1e-12:
            problem = f"charge ${charge:.6f} exceeds the reservation ${reserve:.6f}"
        if problem:
            self._charge(max(charge, reserve), {**entry, "status": "refused", "error": problem})
            raise InvalidUsageError(f"OpenRouter: {problem}")
        self._charge(charge, entry)
        return content, {"prompt_tokens": pt, "completion_tokens": ct, "cost_usd": charge, "model": self.model,
                         "role": base["role"], "attempts": attempt}
