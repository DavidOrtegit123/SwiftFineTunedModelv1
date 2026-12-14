"""DeepSeek API client with strict off-peak UTC enforcement, Keychain auth, and USD budget caps.

Security & cost rules:
- API key is read from macOS Keychain (`deepseek-api-key`) or DEEPSEEK_API_KEY env var and NEVER logged.
- Enforces DeepSeek off-peak UTC windows (50% discount) with a 5-minute safety margin before peak windows.
- Tracks real token usage (`prompt_cache_hit_tokens`, `prompt_cache_miss_tokens`, `completion_tokens`)
  and stops cleanly when `max_budget_usd` is reached.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

API_BASE = "https://api.deepseek.com"

# Official DeepSeek API off-peak pricing ($ per 1M tokens, 50% off peak).
# Conservative upper-bound fallback is used if an unrecognized model ID is selected.
OFF_PEAK_PRICING_PER_1M: dict[str, tuple[float, float, float]] = {
    # model_id: (cache_hit_in, cache_miss_in, output)
    "deepseek-flash": (0.003, 0.15, 0.60),
    "deepseek-v4-pro": (0.022, 0.66, 1.98),
    # Legacy aliases (V3 / R1 conservative off-peak pricing)
    "deepseek-chat": (0.035, 0.14, 0.55),
    "deepseek-reasoner": (0.07, 0.275, 1.10),
}
DEFAULT_CONSERVATIVE_PRICING = (0.044, 0.66, 1.98)


class OffPeakViolationError(RuntimeError):
    """Raised when attempting an API call outside the safe off-peak UTC window."""


class BudgetExceededError(RuntimeError):
    """Raised when cumulative estimated USD spend reaches the configured cap."""


class ModelBudgetExceededError(BudgetExceededError):
    """Raised when a specific model's spend sub-cap (e.g. Pro $0.80 incremental) is reached."""

    def __init__(self, model: str, message: str) -> None:
        super().__init__(message)
        self.model = model


class InvalidUsageError(RuntimeError):
    """Raised when an API response has missing, malformed, inconsistent, or implausible usage.

    Never retried and never recorded as a $0 call — callers must treat the charge as uncertain,
    preserve in-flight state, halt dispatch, and reconcile before restarting.
    """


MESSAGE_FRAMING_BYTES = 128
PROMPT_TOKEN_SLACK = 256


def framed_input_bytes(messages: list[dict[str, str]]) -> int:
    """UTF-8 message byte size plus per-message framing overhead."""
    return sum(len(str(m.get("content") or "").encode("utf-8")) + MESSAGE_FRAMING_BYTES for m in messages)


def max_prompt_tokens_for_framed_bytes(max_framed_bytes: int) -> int:
    """Shared conservative upper bound on accepted prompt_tokens for a framed-byte cap."""
    return max(256, int(max_framed_bytes) + PROMPT_TOKEN_SLACK)


def max_prompt_tokens_bound(messages: list[dict[str, str]]) -> int:
    """Shared conservative upper bound on prompt_tokens used by both validation and reservation."""
    return max_prompt_tokens_for_framed_bytes(framed_input_bytes(messages))


def _require_nonneg_int(val: object, field: str) -> int:
    if type(val) is not int or val < 0:
        raise InvalidUsageError(f"Invalid usage field {field!r}: expected non-negative int, got {val!r}")
    return val


def validate_raw_usage(
    raw_usage: object,
    *,
    messages: list[dict[str, str]],
    max_tokens: int,
    thinking: bool = False,
) -> tuple[int, int, int, int]:
    """Fail-closed validation of raw API `usage` dict before pricing or ledger mutation.

    Returns `(prompt_tokens, cache_hit_tokens, cache_miss_tokens, completion_tokens)`.
    """
    if not isinstance(raw_usage, dict) or not raw_usage:
        raise InvalidUsageError(f"Missing or non-dict API usage payload: {raw_usage!r}")

    if "prompt_tokens" not in raw_usage:
        raise InvalidUsageError("Missing required usage field 'prompt_tokens'")
    if "completion_tokens" not in raw_usage:
        raise InvalidUsageError("Missing required usage field 'completion_tokens'")

    prompt_toks = _require_nonneg_int(raw_usage["prompt_tokens"], "prompt_tokens")
    comp_toks = _require_nonneg_int(raw_usage["completion_tokens"], "completion_tokens")

    details = raw_usage.get("prompt_tokens_details")
    details_cached: int | None = None
    if details is not None:
        if not isinstance(details, dict):
            raise InvalidUsageError(f"Invalid prompt_tokens_details: expected dict, got {details!r}")
        if "cached_tokens" in details and details["cached_tokens"] is not None:
            details_cached = _require_nonneg_int(details["cached_tokens"], "prompt_tokens_details.cached_tokens")

    explicit_hit: int | None = None
    if "prompt_cache_hit_tokens" in raw_usage and raw_usage["prompt_cache_hit_tokens"] is not None:
        explicit_hit = _require_nonneg_int(raw_usage["prompt_cache_hit_tokens"], "prompt_cache_hit_tokens")

    if explicit_hit is not None and details_cached is not None and explicit_hit != details_cached:
        raise InvalidUsageError(
            f"Inconsistent cache hit counts: prompt_cache_hit_tokens={explicit_hit} "
            f"!= prompt_tokens_details.cached_tokens={details_cached}"
        )
    hit_toks: int | None = explicit_hit if explicit_hit is not None else details_cached

    miss_toks: int | None = None
    if "prompt_cache_miss_tokens" in raw_usage and raw_usage["prompt_cache_miss_tokens"] is not None:
        miss_toks = _require_nonneg_int(raw_usage["prompt_cache_miss_tokens"], "prompt_cache_miss_tokens")

    if hit_toks is None and miss_toks is None:
        raise InvalidUsageError(
            "Incomplete cache-split usage: missing prompt_cache_hit_tokens / cached_tokens and prompt_cache_miss_tokens"
        )
    if hit_toks is not None and miss_toks is not None:
        if hit_toks + miss_toks != prompt_toks:
            raise InvalidUsageError(
                f"Inconsistent prompt token split: hit({hit_toks}) + miss({miss_toks}) != prompt_tokens({prompt_toks})"
            )
    elif hit_toks is not None:
        if hit_toks > prompt_toks:
            raise InvalidUsageError(
                f"Inconsistent prompt token split: hit({hit_toks}) > prompt_tokens({prompt_toks})"
            )
        miss_toks = prompt_toks - hit_toks
    else:
        assert miss_toks is not None
        if miss_toks > prompt_toks:
            raise InvalidUsageError(
                f"Inconsistent prompt token split: miss({miss_toks}) > prompt_tokens({prompt_toks})"
            )
        hit_toks = prompt_toks - miss_toks

    if "total_tokens" in raw_usage and raw_usage["total_tokens"] is not None:
        total_toks = _require_nonneg_int(raw_usage["total_tokens"], "total_tokens")
        if total_toks != prompt_toks + comp_toks:
            raise InvalidUsageError(
                f"Inconsistent total_tokens: {total_toks} != prompt({prompt_toks}) + completion({comp_toks})"
            )

    # Implausible zero usage and request-bound checks
    content_bytes = sum(len(str(m.get("content") or "").encode("utf-8")) for m in messages)
    if content_bytes > 0 and prompt_toks <= 0:
        raise InvalidUsageError("Implausible zero prompt_tokens for non-empty messages")

    max_prompt_bound = max_prompt_tokens_bound(messages)
    if prompt_toks > max_prompt_bound:
        raise InvalidUsageError(
            f"prompt_tokens ({prompt_toks}) exceeds request bound ({max_prompt_bound})"
        )

    if comp_toks <= 0:
        raise InvalidUsageError("Implausible zero completion_tokens in API response")
    if not thinking and comp_toks > int(max_tokens):
        raise InvalidUsageError(
            f"completion_tokens ({comp_toks}) exceeds requested max_tokens ({max_tokens})"
        )

    return prompt_toks, hit_toks, miss_toks, comp_toks


def load_api_key() -> str:
    """Load DeepSeek API key from env or macOS Keychain without exposing it."""
    env_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if env_key:
        return env_key
    p = subprocess.run(
        ["security", "find-generic-password", "-s", "deepseek-api-key", "-w"],
        capture_output=True,
        text=True,
    )
    if p.returncode != 0 or not p.stdout.strip():
        raise RuntimeError(
            "Could not read 'deepseek-api-key' from macOS Keychain (and DEEPSEEK_API_KEY is unset)."
        )
    return p.stdout.strip()


def is_off_peak_utc(now_utc: dt.datetime | None = None, margin_minutes: int = 5) -> tuple[bool, str]:
    """Return (is_safe_off_peak, human_reason).

    DeepSeek Peak Hours: Mon–Fri 01:00–04:00 UTC and 06:00–10:00 UTC.
    We apply a safety margin on both edges so in-flight requests never spill into peak billing.
    Weekends (Sat/Sun UTC) are 100% off-peak.
    """
    now = now_utc or dt.datetime.now(dt.timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=dt.timezone.utc)
    else:
        now = now.astimezone(dt.timezone.utc)

    # Monday=0 .. Sunday=6
    if now.weekday() >= 5:
        return True, f"UTC weekend ({now.strftime('%a %H:%M UTC')})"

    mins = now.hour * 60 + now.minute
    peak_windows = [
        (1 * 60 - margin_minutes, 4 * 60 + margin_minutes),   # 00:55–04:05 UTC
        (6 * 60 - margin_minutes, 10 * 60 + margin_minutes),  # 05:55–10:05 UTC
    ]
    for start_m, end_m in peak_windows:
        if start_m <= mins < end_m:
            return False, (
                f"Inside/near peak window at {now.strftime('%a %H:%M UTC')} "
                f"(peak is Mon-Fri 01:00-04:00 & 06:00-10:00 UTC, margin={margin_minutes}m)"
            )
    return True, f"Safe off-peak ({now.strftime('%a %H:%M UTC')})"


def estimate_cost_usd(
    model: str,
    cache_hit_tokens: int,
    cache_miss_tokens: int,
    completion_tokens: int,
    *,
    is_off_peak: bool = True,
) -> float:
    hit_p, miss_p, out_p = OFF_PEAK_PRICING_PER_1M.get(model, DEFAULT_CONSERVATIVE_PRICING)
    mult = 1.0 if is_off_peak else 2.0
    return mult * (
        (cache_hit_tokens / 1_000_000.0) * hit_p
        + (cache_miss_tokens / 1_000_000.0) * miss_p
        + (completion_tokens / 1_000_000.0) * out_p
    )


def estimate_worst_case_request_cost_usd(
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    *,
    is_off_peak: bool = True,
) -> float:
    """Conservative upper-bound USD estimate used to reserve in-flight budget before dispatch.

    Shares `max_prompt_tokens_bound(messages)` with `validate_raw_usage(...)` so no accepted API
    response can ever exceed its pre-dispatch reservation at 0% cache hit and full `max_tokens`.
    """
    est_prompt_tokens = max_prompt_tokens_bound(messages)
    return estimate_cost_usd(
        model,
        cache_hit_tokens=0,
        cache_miss_tokens=est_prompt_tokens,
        completion_tokens=max(1, int(max_tokens)),
        is_off_peak=is_off_peak,
    )


@dataclass
class UsageSummary:
    calls: int = 0
    cache_hit_tokens: int = 0
    cache_miss_tokens: int = 0
    completion_tokens: int = 0
    usd_spent: float = 0.0

    def to_dict(self) -> dict:
        return {
            "calls": self.calls,
            "cache_hit_tokens": self.cache_hit_tokens,
            "cache_miss_tokens": self.cache_miss_tokens,
            "completion_tokens": self.completion_tokens,
            "usd_spent": round(self.usd_spent, 5),
        }


class DeepSeekClient:
    """Thread-safe DeepSeek API client with off-peak gate, in-flight reservation, and persistent USD budget cap."""

    def __init__(
        self,
        *,
        max_budget_usd: float = 4.50,
        off_peak_only: bool = True,
        margin_minutes: int = 5,
        timeout_s: int = 120,
        initial_usd_spent: float = 0.0,
        budget_state_path: Path | str | None = None,
        api_key: str | None = None,
        model_budget_caps: dict[str, float] | None = None,
        call_log_path: Path | str | None = None,
    ) -> None:
        self._api_key = api_key if api_key is not None else load_api_key()
        self.max_budget_usd = float(max_budget_usd)
        self.off_peak_only = off_peak_only
        self.margin_minutes = margin_minutes
        self.timeout_s = timeout_s
        self._lock = threading.Lock()
        self._reserved_usd: float = 0.0
        self._reserved_by_model: dict[str, float] = {}
        self.model_budget_caps: dict[str, float] = {
            str(k): float(v) for k, v in (model_budget_caps or {}).items()
        }
        self.usage_by_model: dict[str, dict[str, float | int]] = {}
        self.usage_by_role: dict[str, dict[str, float | int]] = {}
        self.session_usd_by_model: dict[str, float] = {}
        self.budget_state_path: Path | None = Path(budget_state_path) if budget_state_path else None
        self.call_log_path: Path | None = Path(call_log_path) if call_log_path else None
        self.usage = UsageSummary(usd_spent=float(initial_usd_spent))
        if self.budget_state_path and self.budget_state_path.exists():
            self._load_persisted_usage()

    def _load_persisted_usage(self) -> None:
        assert self.budget_state_path is not None
        try:
            data = json.loads(self.budget_state_path.read_text(encoding="utf-8"))
        except Exception as e:
            raise RuntimeError(f"Failed to read budget state {self.budget_state_path}: {e}") from e
        persisted_usd = float(data.get("usd_spent_exact", data.get("usd_spent", 0.0)))
        self.usage.calls = max(self.usage.calls, int(data.get("calls", 0)))
        self.usage.cache_hit_tokens = max(self.usage.cache_hit_tokens, int(data.get("cache_hit_tokens", 0)))
        self.usage.cache_miss_tokens = max(self.usage.cache_miss_tokens, int(data.get("cache_miss_tokens", 0)))
        self.usage.completion_tokens = max(self.usage.completion_tokens, int(data.get("completion_tokens", 0)))
        self.usage.usd_spent = max(self.usage.usd_spent, persisted_usd)
        for m, st in (data.get("usage_by_model") or {}).items():
            self.usage_by_model[str(m)] = {
                "calls": int(st.get("calls", 0)),
                "usd_spent": float(st.get("usd_spent", 0.0)),
            }
        for r, st in (data.get("usage_by_role") or {}).items():
            self.usage_by_role[str(r)] = {
                "calls": int(st.get("calls", 0)),
                "usd_spent": float(st.get("usd_spent", 0.0)),
            }

    def _persist_usage_locked(self) -> None:
        if not self.budget_state_path:
            return
        self.budget_state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            **self.usage.to_dict(),
            "usd_spent_exact": self.usage.usd_spent,
            "max_budget_usd": self.max_budget_usd,
            "usage_by_model": {
                m: {"calls": int(st["calls"]), "usd_spent": round(float(st["usd_spent"]), 6)}
                for m, st in sorted(self.usage_by_model.items())
            },
            "usage_by_role": {
                r: {"calls": int(st["calls"]), "usd_spent": round(float(st["usd_spent"]), 6)}
                for r, st in sorted(self.usage_by_role.items())
            },
            "updated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        }
        tmp = self.budget_state_path.with_suffix(self.budget_state_path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, self.budget_state_path)

    def _log_call_locked(self, entry: dict) -> None:
        if not self.call_log_path:
            return
        self.call_log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.call_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    @property
    def reserved_usd(self) -> float:
        with self._lock:
            return self._reserved_usd

    def remaining_budget_usd(self) -> float:
        with self._lock:
            return max(0.0, self.max_budget_usd - self.usage.usd_spent - self._reserved_usd)

    def model_spent_usd(self, model: str) -> float:
        with self._lock:
            return float((self.usage_by_model.get(model) or {}).get("usd_spent", 0.0))

    def remaining_model_budget_usd(self, model: str) -> float | None:
        with self._lock:
            if model not in self.model_budget_caps:
                return None
            cap = self.model_budget_caps[model]
            spent = float((self.usage_by_model.get(model) or {}).get("usd_spent", 0.0))
            res = float(self._reserved_by_model.get(model, 0.0))
            return max(0.0, cap - spent - res)

    def can_afford_with_reserve(
        self,
        model: str,
        messages: list[dict[str, str]],
        max_tokens: int,
        *,
        reserve_floor_usd: float = 0.0,
        is_off_peak: bool = True,
    ) -> bool:
        """Check whether worst-case cost fits under both global and model caps while keeping `reserve_floor_usd`."""
        wc = estimate_worst_case_request_cost_usd(model, messages, max_tokens, is_off_peak=is_off_peak)
        with self._lock:
            global_rem = self.max_budget_usd - self.usage.usd_spent - self._reserved_usd
            if global_rem - wc < reserve_floor_usd:
                return False
            if model in self.model_budget_caps:
                m_spent = float((self.usage_by_model.get(model) or {}).get("usd_spent", 0.0))
                m_res = float(self._reserved_by_model.get(model, 0.0))
                m_rem = self.model_budget_caps[model] - m_spent - m_res
                if m_rem - wc < reserve_floor_usd:
                    return False
        return True

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "User-Agent": "SwiftFineTunedModelv1/1.0",
        }

    def list_models(self) -> list[str]:
        req = urllib.request.Request(f"{API_BASE}/models", headers=self._headers())
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        return [m["id"] for m in payload.get("data", []) if "id" in m]

    def get_balance(self) -> dict:
        req = urllib.request.Request(f"{API_BASE}/user/balance", headers=self._headers())
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def check_gates(self, *, additional_reserve_usd: float = 0.0) -> bool:
        """Check off-peak window and budget cap. Returns current `is_off_peak` bool."""
        ok_off_peak, reason = is_off_peak_utc(margin_minutes=self.margin_minutes)
        if self.off_peak_only and not ok_off_peak:
            raise OffPeakViolationError(reason)
        with self._lock:
            projected = self.usage.usd_spent + self._reserved_usd + additional_reserve_usd
            if projected > self.max_budget_usd or (
                additional_reserve_usd == 0.0 and self.usage.usd_spent + self._reserved_usd >= self.max_budget_usd
            ):
                raise BudgetExceededError(
                    f"Budget cap reached: spent=${self.usage.usd_spent:.4f} + "
                    f"reserved=${self._reserved_usd:.4f} + req=${additional_reserve_usd:.4f} "
                    f"> cap=${self.max_budget_usd:.4f}"
                )
        return ok_off_peak

    def _reserve_budget(self, reserve_usd: float, *, model: str | None = None) -> None:
        with self._lock:
            projected = self.usage.usd_spent + self._reserved_usd + reserve_usd
            if projected > self.max_budget_usd:
                raise BudgetExceededError(
                    f"Budget reservation rejected: spent=${self.usage.usd_spent:.4f} + "
                    f"reserved=${self._reserved_usd:.4f} + req=${reserve_usd:.4f} "
                    f"> cap=${self.max_budget_usd:.4f}"
                )
            if model and model in self.model_budget_caps:
                m_spent = float((self.usage_by_model.get(model) or {}).get("usd_spent", 0.0))
                m_res = float(self._reserved_by_model.get(model, 0.0))
                m_cap = self.model_budget_caps[model]
                if m_spent + m_res + reserve_usd > m_cap:
                    raise ModelBudgetExceededError(
                        model,
                        f"Model '{model}' budget reservation rejected: spent=${m_spent:.4f} + "
                        f"reserved=${m_res:.4f} + req=${reserve_usd:.4f} > cap=${m_cap:.4f}",
                    )
                self._reserved_by_model[model] = m_res + reserve_usd
            self._reserved_usd += reserve_usd

    def _release_budget(self, reserve_usd: float, *, model: str | None = None) -> None:
        with self._lock:
            self._reserved_usd = max(0.0, self._reserved_usd - reserve_usd)
            if model and model in self._reserved_by_model:
                self._reserved_by_model[model] = max(0.0, self._reserved_by_model[model] - reserve_usd)

    def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.6,
        max_tokens: int = 2400,
        thinking: bool = False,
        retries: int = 4,
        role: str = "other",
        seed_id: str | None = None,
        root_id: str | None = None,
    ) -> tuple[str, dict]:
        """Send one chat completion request with retries, off-peak gate, in-flight reservation, and persistent budget tracking."""
        is_off_peak = self.check_gates()
        reserve_usd = estimate_worst_case_request_cost_usd(
            model, messages, max_tokens, is_off_peak=is_off_peak
        )
        self._reserve_budget(reserve_usd, model=model)
        try:
            payload_obj: dict = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "thinking": {"type": "enabled" if thinking else "disabled"},
            }
            body = json.dumps(payload_obj).encode("utf-8")

            last_err: Exception | None = None
            for attempt in range(retries):
                ok_off_peak, reason = is_off_peak_utc(margin_minutes=self.margin_minutes)
                if self.off_peak_only and not ok_off_peak:
                    raise OffPeakViolationError(reason)
                req = urllib.request.Request(
                    f"{API_BASE}/chat/completions",
                    data=body,
                    headers=self._headers(),
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                        payload = json.loads(resp.read().decode("utf-8"))
                    if not isinstance(payload, dict) or not isinstance(payload.get("choices"), list) or not payload["choices"]:
                        raise InvalidUsageError("Malformed API response: missing choices")
                    choice = payload["choices"][0].get("message")
                    if not isinstance(choice, dict):
                        raise InvalidUsageError("Malformed API response: missing choice message")
                    content = choice.get("content") or ""
                    prompt_toks, hit_toks, miss_toks, comp_toks = validate_raw_usage(
                        payload.get("usage"),
                        messages=messages,
                        max_tokens=max_tokens,
                        thinking=thinking,
                    )
                    cost = estimate_cost_usd(
                        model, hit_toks, miss_toks, comp_toks, is_off_peak=ok_off_peak
                    )
                    with self._lock:
                        self.usage.calls += 1
                        self.usage.cache_hit_tokens += hit_toks
                        self.usage.cache_miss_tokens += miss_toks
                        self.usage.completion_tokens += comp_toks
                        self.usage.usd_spent += cost
                        m_entry = self.usage_by_model.setdefault(model, {"calls": 0, "usd_spent": 0.0})
                        m_entry["calls"] = int(m_entry["calls"]) + 1
                        m_entry["usd_spent"] = float(m_entry["usd_spent"]) + cost
                        r_entry = self.usage_by_role.setdefault(role, {"calls": 0, "usd_spent": 0.0})
                        r_entry["calls"] = int(r_entry["calls"]) + 1
                        r_entry["usd_spent"] = float(r_entry["usd_spent"]) + cost
                        self.session_usd_by_model[model] = self.session_usd_by_model.get(model, 0.0) + cost
                        self._persist_usage_locked()
                        self._log_call_locked(
                            {
                                "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                                "model": model,
                                "role": role,
                                "seed_id": seed_id,
                                "root_id": root_id,
                                "attempt": attempt + 1,
                                "status": "ok",
                                "cache_hit_tokens": hit_toks,
                                "cache_miss_tokens": miss_toks,
                                "completion_tokens": comp_toks,
                                "cost_usd": round(cost, 8),
                                "is_off_peak": ok_off_peak,
                            }
                        )
                    return content, {
                        "prompt_tokens": prompt_toks,
                        "cache_hit_tokens": hit_toks,
                        "cache_miss_tokens": miss_toks,
                        "completion_tokens": comp_toks,
                        "cost_usd": cost,
                        "model": model,
                        "role": role,
                        "attempts": attempt + 1,
                    }
                except InvalidUsageError as e:
                    with self._lock:
                        self._log_call_locked(
                            {
                                "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                                "model": model,
                                "role": role,
                                "seed_id": seed_id,
                                "root_id": root_id,
                                "attempt": attempt + 1,
                                "status": "invalid_usage",
                                "charge_uncertain": True,
                                "cost_usd": None,
                                "is_off_peak": ok_off_peak,
                                "error": str(e)[:200],
                            }
                        )
                    raise
                except urllib.error.HTTPError as e:
                    detail = ""
                    try:
                        detail = e.read().decode("utf-8", errors="replace")[:300]
                    except Exception:
                        pass
                    last_err = RuntimeError(f"HTTP {e.code}: {detail}")
                    uncertain_http = e.code >= 500 or e.code == 408
                    with self._lock:
                        self._log_call_locked(
                            {
                                "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                                "model": model,
                                "role": role,
                                "seed_id": seed_id,
                                "root_id": root_id,
                                "attempt": attempt + 1,
                                "status": f"http_{e.code}",
                                "charge_uncertain": uncertain_http,
                                "cost_usd": None if uncertain_http else 0.0,
                                "is_off_peak": ok_off_peak,
                                "error": detail[:200],
                            }
                        )
                    if e.code in (400, 401, 402, 404):
                        raise last_err
                    time.sleep(min(30, 2 ** (attempt + 1)))
                except Exception as e:
                    last_err = e
                    with self._lock:
                        self._log_call_locked(
                            {
                                "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                                "model": model,
                                "role": role,
                                "seed_id": seed_id,
                                "root_id": root_id,
                                "attempt": attempt + 1,
                                "status": "exception",
                                "charge_uncertain": True,
                                "cost_usd": None,
                                "is_off_peak": ok_off_peak,
                                "error": str(e)[:200],
                            }
                        )
                    if attempt + 1 < retries:
                        time.sleep(min(20, 2 ** (attempt + 1)))
            raise RuntimeError(f"DeepSeek request failed after {retries} retries: {last_err}")
        finally:
            self._release_budget(reserve_usd, model=model)


if __name__ == "__main__":
    ok, reason = is_off_peak_utc()
    print(f"Off-peak check: ok={ok} ({reason})")
    client = DeepSeekClient(max_budget_usd=0.0, off_peak_only=False)
    print("Available models:", client.list_models())
    print("Account balance:", json.dumps(client.get_balance(), indent=2))
