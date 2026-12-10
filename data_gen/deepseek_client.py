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
) -> float:
    hit_p, miss_p, out_p = OFF_PEAK_PRICING_PER_1M.get(model, DEFAULT_CONSERVATIVE_PRICING)
    return (
        (cache_hit_tokens / 1_000_000.0) * hit_p
        + (cache_miss_tokens / 1_000_000.0) * miss_p
        + (completion_tokens / 1_000_000.0) * out_p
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
    """Thread-safe DeepSeek API client with off-peak gate and hard USD budget cap."""

    def __init__(
        self,
        *,
        max_budget_usd: float = 4.50,
        off_peak_only: bool = True,
        margin_minutes: int = 5,
        timeout_s: int = 120,
        initial_usd_spent: float = 0.0,
    ) -> None:
        self._api_key = load_api_key()
        self.max_budget_usd = max_budget_usd
        self.off_peak_only = off_peak_only
        self.margin_minutes = margin_minutes
        self.timeout_s = timeout_s
        self._lock = threading.Lock()
        self.usage = UsageSummary(usd_spent=initial_usd_spent)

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

    def check_gates(self) -> None:
        if self.off_peak_only:
            ok, reason = is_off_peak_utc(margin_minutes=self.margin_minutes)
            if not ok:
                raise OffPeakViolationError(reason)
        with self._lock:
            if self.usage.usd_spent >= self.max_budget_usd:
                raise BudgetExceededError(
                    f"Budget cap reached: ${self.usage.usd_spent:.4f} >= ${self.max_budget_usd:.4f}"
                )

    def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.6,
        max_tokens: int = 2400,
        thinking: bool = False,
        retries: int = 4,
    ) -> tuple[str, dict]:
        """Send one chat completion request with retries, off-peak gate, and budget tracking."""
        self.check_gates()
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
            self.check_gates()
            req = urllib.request.Request(
                f"{API_BASE}/chat/completions",
                data=body,
                headers=self._headers(),
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                choice = payload["choices"][0]["message"]
                content = choice.get("content") or ""
                u = payload.get("usage") or {}
                prompt_toks = int(u.get("prompt_tokens", 0))
                hit_toks = int(
                    u.get(
                        "prompt_cache_hit_tokens",
                        (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                    )
                )
                miss_toks = int(u.get("prompt_cache_miss_tokens", max(0, prompt_toks - hit_toks)))
                comp_toks = int(u.get("completion_tokens", 0))
                cost = estimate_cost_usd(model, hit_toks, miss_toks, comp_toks)
                with self._lock:
                    self.usage.calls += 1
                    self.usage.cache_hit_tokens += hit_toks
                    self.usage.cache_miss_tokens += miss_toks
                    self.usage.completion_tokens += comp_toks
                    self.usage.usd_spent += cost
                return content, {
                    "cache_hit_tokens": hit_toks,
                    "cache_miss_tokens": miss_toks,
                    "completion_tokens": comp_toks,
                    "cost_usd": cost,
                }
            except urllib.error.HTTPError as e:
                detail = ""
                try:
                    detail = e.read().decode("utf-8", errors="replace")[:300]
                except Exception:
                    pass
                last_err = RuntimeError(f"HTTP {e.code}: {detail}")
                if e.code in (400, 401, 402, 404):
                    raise last_err
                time.sleep(min(30, 2 ** (attempt + 1)))
            except Exception as e:
                last_err = e
                time.sleep(min(20, 2 ** (attempt + 1)))
        raise RuntimeError(f"DeepSeek request failed after {retries} retries: {last_err}")


if __name__ == "__main__":
    ok, reason = is_off_peak_utc()
    print(f"Off-peak check: ok={ok} ({reason})")
    client = DeepSeekClient(max_budget_usd=0.0, off_peak_only=False)
    print("Available models:", client.list_models())
    print("Account balance:", json.dumps(client.get_balance(), indent=2))
