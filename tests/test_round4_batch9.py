"""Offline regression tests for Round 4 §2 Batch 9:
- Shared prompt-token upper bound & two-call reservation ($0.0040368 <= $0.0041)
- Exact Astra $0.004 two-call mock blocked before unaffordable 2nd request
- Tight caps, concurrent partial waves, uncertain HTTP/transport errors, interruption & restart
- Strict review evidence binding (ID, family, track, source_sha256, blind, runs=2, stdout)
- Blocked sibling & family regression protection
- Named-argument Swift assembly verification across all control & probe helpers
- Non-generic breadth stops, duplicate stops, yield stops, and live Checkpoint 8 control pin
"""
from __future__ import annotations

import ast
import copy
import hashlib
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock
import urllib.error

from data_gen import deepseek_client as dc
from data_gen import round4_batch8 as b8
from data_gen import round4_batch9 as b9
from data_gen import round4_batch9_control as b9c
from data_gen import round4_batch9_prep as b9p
from data_gen.dedup import file_sha256
from data_gen.round4_batch5 import fingerprint
from data_gen.round4_lineage import _read_jsonl
from data_gen.round4_quality import ROOT


class _FakeHTTPResponse:
    def __init__(self, payload: dict) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *exc) -> None:
        return None


def _max_envelope_messages() -> list[dict[str, str]]:
    """Exact Astra repro: two messages of 1,000 and 4,744 ASCII bytes => 6,000 framed bytes."""
    return [
        {"role": "system", "content": "a" * 1000},
        {"role": "user", "content": "b" * 4744},
    ]


class TestBatch9ReservationAndClient(unittest.TestCase):
    def test_shared_prompt_bound_and_rate_reserve_verification(self) -> None:
        msgs = _max_envelope_messages()
        self.assertEqual(dc.framed_input_bytes(msgs), 6000)
        self.assertEqual(dc.max_prompt_tokens_bound(msgs), 6256)
        self.assertEqual(dc.max_prompt_tokens_for_framed_bytes(6000), 6256)

        info = b9.verify_flash_rates_and_reserve()
        self.assertEqual(info["max_prompt_tokens_bound"], 6256)
        self.assertAlmostEqual(info["worst_case_gen_usd"], 0.0021384, places=7)
        self.assertAlmostEqual(info["worst_case_indep_verify_usd"], 0.0018984, places=7)
        self.assertAlmostEqual(info["worst_case_two_call_usd"], 0.0040368, places=7)
        self.assertGreaterEqual(info["root_reserve_usd"], info["worst_case_two_call_usd"])
        self.assertEqual(info["root_reserve_usd"], 0.0041)

        # Single-request worst-case cost matches validate_raw_usage upper bound exactly
        wc_gen = dc.estimate_worst_case_request_cost_usd("deepseek-flash", msgs, 2000, is_off_peak=True)
        wc_indep = dc.estimate_worst_case_request_cost_usd("deepseek-flash", msgs, 1600, is_off_peak=True)
        self.assertAlmostEqual(wc_gen + wc_indep, 0.0040368, places=10)

    def test_exact_astra_two_call_004_mock_blocked_before_overspend(self) -> None:
        """Exact Astra mock: $0.004 cap, 6,000 framed bytes, 6,256 misses, 2,000 then 1,600 output.
        Must block the 2nd call BEFORE sending HTTP on BOTH _Batch8Client and _Batch9Client.
        """
        msgs = _max_envelope_messages()
        resp1 = _FakeHTTPResponse({
            "choices": [{"message": {"content": "gen reply"}}],
            "usage": {
                "prompt_tokens": 6256,
                "prompt_cache_hit_tokens": 0,
                "prompt_cache_miss_tokens": 6256,
                "completion_tokens": 2000,
                "total_tokens": 8256,
            },
        })
        resp2 = _FakeHTTPResponse({
            "choices": [{"message": {"content": "verify reply"}}],
            "usage": {
                "prompt_tokens": 6256,
                "prompt_cache_hit_tokens": 0,
                "prompt_cache_miss_tokens": 6256,
                "completion_tokens": 1600,
                "total_tokens": 7856,
            },
        })
        for client_cls in (b8._Batch8Client, b9._Batch9Client):
            with self.subTest(client=client_cls.__name__), tempfile.TemporaryDirectory() as td:
                budget_path = Path(td) / "budget.json"
                call_log = Path(td) / "calls.jsonl"
                client = client_cls(
                    max_budget_usd=0.004,
                    off_peak_only=True,
                    budget_state_path=budget_path,
                    call_log_path=call_log,
                    api_key="test-key",
                )
                # Pre-dispatch gate for Batch 9 already rejects 1 root at $0.004 < $0.0041
                with mock.patch.object(dc, "is_off_peak_utc", return_value=(True, "ok")):
                    with self.assertRaises(dc.BudgetExceededError):
                        client.check_gates(additional_reserve_usd=b9.ROOT_RESERVE)

                urlopen_mock = mock.Mock(side_effect=[resp1, resp2])
                with mock.patch.object(dc, "is_off_peak_utc", return_value=(True, "ok")), \
                     mock.patch.object(dc.urllib.request, "urlopen", urlopen_mock):
                    # Call 1 fits ($0.0021384 <= $0.004)
                    _, u1 = client.chat(
                        model="deepseek-flash",
                        messages=msgs,
                        max_tokens=2000,
                        role="gen",
                    )
                    self.assertAlmostEqual(u1["cost_usd"], 0.0021384, places=10)
                    # Call 2 needs $0.0018984, remaining is $0.0018616 -> MUST fail BEFORE HTTP
                    with self.assertRaises(dc.BudgetExceededError):
                        client.chat(
                            model="deepseek-flash",
                            messages=msgs,
                            max_tokens=1600,
                            role="indep_verify",
                        )
                self.assertEqual(urlopen_mock.call_count, 1)
                self.assertAlmostEqual(client.usage.usd_spent, 0.0021384, places=10)
                self.assertLessEqual(client.usage.usd_spent, 0.004)
                self.assertEqual(client.reserved_usd, 0.0)

    def test_two_worst_case_calls_succeed_under_0041_reserve(self) -> None:
        msgs = _max_envelope_messages()
        responses = [
            _FakeHTTPResponse({
                "choices": [{"message": {"content": "gen"}}],
                "usage": {
                    "prompt_tokens": 6256,
                    "prompt_cache_hit_tokens": 0,
                    "prompt_cache_miss_tokens": 6256,
                    "completion_tokens": 2000,
                    "total_tokens": 8256,
                },
            }),
            _FakeHTTPResponse({
                "choices": [{"message": {"content": "verify"}}],
                "usage": {
                    "prompt_tokens": 6256,
                    "prompt_cache_hit_tokens": 0,
                    "prompt_cache_miss_tokens": 6256,
                    "completion_tokens": 1600,
                    "total_tokens": 7856,
                },
            }),
        ]
        with tempfile.TemporaryDirectory() as td:
            client = b9._Batch9Client(
                max_budget_usd=b9.ROOT_RESERVE,
                off_peak_only=True,
                budget_state_path=Path(td) / "budget.json",
                call_log_path=Path(td) / "calls.jsonl",
                api_key="test-key",
            )
            with mock.patch.object(dc, "is_off_peak_utc", return_value=(True, "ok")), \
                 mock.patch.object(dc.urllib.request, "urlopen", side_effect=responses):
                client.check_gates(additional_reserve_usd=b9.ROOT_RESERVE)
                client.chat(model="deepseek-flash", messages=msgs, max_tokens=2000, role="gen")
                client.chat(model="deepseek-flash", messages=msgs, max_tokens=1600, role="indep_verify")
            self.assertAlmostEqual(client.usage.usd_spent, 0.0040368, places=10)
            self.assertLessEqual(client.usage.usd_spent, b9.ROOT_RESERVE)

    def test_uncertain_http_5xx_408_and_transport_errors_require_reconciliation(self) -> None:
        msgs = [{"role": "user", "content": "Write Swift."}]
        err_cases = [
            ("http_504", urllib.error.HTTPError("https://api.deepseek.com", 504, "Gateway Timeout", {}, io.BytesIO(b"timeout"))),
            ("http_500", urllib.error.HTTPError("https://api.deepseek.com", 500, "Server Error", {}, io.BytesIO(b"err"))),
            ("http_408", urllib.error.HTTPError("https://api.deepseek.com", 408, "Request Timeout", {}, io.BytesIO(b"req timeout"))),
            ("transport_timeout", TimeoutError("socket timed out")),
        ]
        for label, exc in err_cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as td:
                budget_path = Path(td) / "budget.json"
                call_log = Path(td) / "calls.jsonl"
                client = b9._Batch9Client(
                    max_budget_usd=b9.CAP,
                    off_peak_only=True,
                    initial_usd_spent=b9.START,
                    budget_state_path=budget_path,
                    call_log_path=call_log,
                    api_key="test-key",
                )
                with mock.patch.object(dc, "is_off_peak_utc", return_value=(True, "ok")), \
                     mock.patch.object(dc.urllib.request, "urlopen", side_effect=exc), \
                     mock.patch.object(dc.time, "sleep"):
                    with self.assertRaises(RuntimeError):
                        client.chat(
                            model="deepseek-flash",
                            messages=msgs,
                            max_tokens=2000,
                            role="gen",
                            seed_id="r4_q2_001621",
                            root_id="root_x",
                        )
                self.assertEqual(client.usage.calls, 0)
                self.assertAlmostEqual(client.usage.usd_spent, b9.START, places=12)
                self.assertFalse(budget_path.exists())
                entries = [json.loads(ln) for ln in call_log.read_text(encoding="utf-8").splitlines()]
                self.assertEqual(len(entries), 1)
                self.assertTrue(entries[0]["charge_uncertain"])
                self.assertIsNone(entries[0]["cost_usd"])

                # Reconciliation MUST reject uncertain logged calls
                b8_ledger = {"calls": 10, "usd_spent_exact": b9.START, "cache_hit_tokens": 0, "cache_miss_tokens": 0, "completion_tokens": 0}
                with self.assertRaises(ValueError):
                    b9._check_batch9_calls([], entries, b8_ledger, dict(b8_ledger))

    def test_envelope_no_thinking_no_truncation_no_non_flash(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            client = b9._Batch9Client(
                max_budget_usd=b9.CAP,
                off_peak_only=True,
                initial_usd_spent=b9.START,
                budget_state_path=Path(td) / "budget.json",
                call_log_path=Path(td) / "calls.jsonl",
                api_key="test-key",
            )
            with self.assertRaises(dc.BudgetExceededError):
                client.chat(model="deepseek-flash", messages=[{"role": "user", "content": "hi"}], max_tokens=2000, role="gen", thinking=True)
            with self.assertRaises(dc.BudgetExceededError):
                client.chat(model="deepseek-v4-pro", messages=[{"role": "user", "content": "hi"}], max_tokens=2000, role="gen")
            with self.assertRaises(dc.BudgetExceededError):
                client.chat(model="deepseek-flash", messages=[{"role": "user", "content": "x" * 5873}], max_tokens=2000, role="gen")
            with self.assertRaises(dc.BudgetExceededError):
                client.chat(model="deepseek-flash", messages=[{"role": "user", "content": "hi"}], max_tokens=2001, role="gen")
            with self.assertRaises(dc.BudgetExceededError):
                client.chat(model="deepseek-flash", messages=[{"role": "user", "content": "hi"}], max_tokens=1601, role="indep_verify")


_CACHED_OV8: dict | None = None
_CACHED_OV7: dict | None = None


def _get_ov8() -> dict:
    global _CACHED_OV8
    if _CACHED_OV8 is None:
        _CACHED_OV8 = b9c.validate_batch8_control_overlay()
    return _CACHED_OV8


def _get_ov7() -> dict:
    global _CACHED_OV7
    if _CACHED_OV7 is None:
        _CACHED_OV7 = b9c.validate_batch7_stage1_decision_overlay()
    return _CACHED_OV7


class TestBatch9ReviewEvidenceBinding(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ov8 = _get_ov8()
        cls.ov7 = _get_ov7()
        cls.b8_sft = _read_jsonl(b8.STAGE_DIR / b8.SFT_FILE)
        cls.b8_reviews = _read_jsonl(b8.STAGE_DIR / b8.REVIEW_FILE)

    def test_quality_batch8_rejects_tampered_stdout_family_track_and_evidence(self) -> None:
        # Baseline succeeds
        summary, awaiting, net_ctx, net_algo = b8.quality_batch8(
            self.ov7["pairs"]["sft"],
            self.ov7["all_conservative_flags"],
            self.b8_sft,
            self.b8_reviews,
        )
        self.assertEqual((summary["eligible"]["algo_unit"], summary["eligible"]["context_unit"]), (75, 49))
        self.assertEqual((net_ctx, net_algo, len(awaiting)), (3, 3, 0))

        # Find first accepted review (r4_q2_001502)
        acc_idx = next(i for i, r in enumerate(self.b8_reviews) if r["decision"] == "accept")

        tamper_cases = [
            ("wrong_observed_both", {"observed_stdout": ["WRONG", "WRONG"]}),
            ("mismatched_observed_pair", {"observed_stdout": [self.b8_reviews[acc_idx]["expected_stdout"], "WRONG"]}),
            ("single_observed", {"observed_stdout": [self.b8_reviews[acc_idx]["expected_stdout"]]}),
            ("missing_expected_stdout", {"expected_stdout": None}),
            ("wrong_family_id", {"family_id": "fam_0000000000000000"}),
            ("wrong_track", {"track": "algo_unit"}),
            ("wrong_source_sha256", {"source_sha256": "0" * 64}),
            ("missing_note", {"note": "   "}),
            ("runs_not_2", {"runs": 1}),
            ("runs_bool", {"runs": True}),
            ("status_not_pass", {"status": "stdout_mismatch"}),
            ("empty_probe", {"probe": ""}),
        ]
        for name, patch in tamper_cases:
            with self.subTest(case=name):
                revs = copy.deepcopy(self.b8_reviews)
                revs[acc_idx].update(patch)
                with self.assertRaises(ValueError):
                    b8.quality_batch8(
                        self.ov7["pairs"]["sft"],
                        self.ov7["all_conservative_flags"],
                        self.b8_sft,
                        revs,
                    )

    def test_quality_batch9_strict_binding_breadth_and_blocked_sibling(self) -> None:
        # Fabricate two synthetic Batch 9 context rows: 1 Generics, 1 Protocols
        template = copy.deepcopy(next(r for r in self.b8_sft if r["id"] == "r4_q2_001502"))
        row_gen = copy.deepcopy(template)
        row_gen.update({
            "id": "r4_q2_001621",
            "batch_id": 9,
            "track": "context_unit",
            "category": "Generics & Where Constraints",
            "root_id": "root_b9_gen_01",
            "family_id": "fam_b9_gen_01",
            "anchor_id": "anchor_b9_gen_01",
            "root_fingerprint": "fp_b9_gen_01",
            "independently_verified": True,
            "context": "struct GenAContext { var x: Int }",
            "tests": "assert(GenA().v == 1)",
            "user": "Batch 9 synthetic generic prompt A unique tokens alpha bravo charlie",
            "assistant": "```swift\nstruct GenA { let v = 1 }\n```",
        })
        row_proto = copy.deepcopy(template)
        row_proto.update({
            "id": "r4_q2_001623",
            "batch_id": 9,
            "track": "context_unit",
            "category": "Protocols, Associated Types & Scope",
            "root_id": "root_b9_proto_01",
            "family_id": "fam_b9_proto_01",
            "anchor_id": "anchor_b9_proto_01",
            "root_fingerprint": "fp_b9_proto_01",
            "independently_verified": True,
            "independent_verifier": "deepseek-flash",
            "independent_status": "indep_pass",
            "repaired": False,
            "train_only": False,
            "context": "protocol ProtoBContext { func tag() -> String }",
            "tests": "assert(ProtoB().tag() == \"b\")",
            "user": "Batch 9 synthetic protocol prompt B distinct delta echo foxtrot",
            "assistant": "```swift\nstruct ProtoB: ProtoBContext { func tag() -> String { \"b\" } }\n```",
        })
        row_gen.update({
            "independent_verifier": "deepseek-flash",
            "independent_status": "indep_pass",
            "repaired": False,
            "train_only": False,
        })

        def _make_rev(row: dict, decision: str = "accept") -> dict:
            return {
                "id": row["id"],
                "track": row["track"],
                "family_id": row["family_id"],
                "source_sha256": fingerprint(row),
                "note": "Verified clean contract and boundaries.",
                "probe": "assert(true)\nprint(\"ok\")",
                "expected_stdout": "ok",
                "observed_stdout": ["ok", "ok"],
                "status": "pass",
                "runs": 2,
                "decision": decision,
            }

        revs = [_make_rev(row_gen, "accept"), _make_rev(row_proto, "accept")]
        summary, awaiting, net_ctx, breadth = b9.quality_batch9(
            self.ov8["pairs"]["sft"],
            self.ov8["all_conservative_flags"],
            [row_gen, row_proto],
            revs,
        )
        self.assertEqual(summary["eligible"]["algo_unit"], 75)
        self.assertEqual(summary["eligible"]["context_unit"], 51)
        self.assertEqual(net_ctx, 2)
        self.assertEqual(breadth["net_new_generics"], 1)
        self.assertEqual(breadth["net_new_non_generics"], 1)
        self.assertEqual(breadth["distinct_non_generic_categories"], 1)
        self.assertEqual(awaiting, {})

        # Tamper observed_stdout -> fail closed
        bad_revs = copy.deepcopy(revs)
        bad_revs[0]["observed_stdout"] = ["bad", "bad"]
        with self.assertRaises(ValueError):
            b9.quality_batch9(self.ov8["pairs"]["sft"], self.ov8["all_conservative_flags"], [row_gen, row_proto], bad_revs)

        # Blocked sibling sharing family_id with an accepted row must block the whole family!
        row_sib = copy.deepcopy(row_proto)
        row_sib["id"] = "r4_q2_001624"
        row_sib["user"] = "Batch 9 synthetic protocol sibling"
        rev_sib = _make_rev(row_sib, "exclude")
        summary2, _, net_ctx2, breadth2 = b9.quality_batch9(
            self.ov8["pairs"]["sft"],
            self.ov8["all_conservative_flags"],
            [row_gen, row_proto, row_sib],
            [revs[0], revs[1], rev_sib],
        )
        self.assertEqual(net_ctx2, 1)  # Only row_gen survives; row_proto blocked by sibling!
        self.assertEqual(breadth2["net_new_non_generics"], 0)
        self.assertEqual(summary2["eligible"]["context_unit"], 50)

        # Sibling colliding with an existing baseline accepted family (001502) and excluded -> regression error!
        row_reg = copy.deepcopy(template)
        row_reg["id"] = "r4_q2_001625"
        row_reg["batch_id"] = 9
        row_reg["independent_verifier"] = "deepseek-flash"
        row_reg["independent_status"] = "indep_pass"
        row_reg["repaired"] = False
        row_reg["train_only"] = False
        rev_reg = _make_rev(row_reg, "exclude")
        with self.assertRaises(ValueError):
            b9.quality_batch9(
                self.ov8["pairs"]["sft"],
                self.ov8["all_conservative_flags"],
                [row_reg],
                [rev_reg],
            )

        # Astra repro #1a: masked survivor loss (accepted row_proto + excluded sibling of 001502 keeps count at 49!)
        with self.assertRaises(ValueError):
            b9.quality_batch9(
                self.ov8["pairs"]["sft"],
                self.ov8["all_conservative_flags"],
                [row_proto, row_reg],
                [revs[1], rev_reg],
            )

        # Astra repro #1b: pinned slot mismatch (001622 is Generics in catalog, claiming Protocols -> rejected!)
        row_wrong_cat = copy.deepcopy(row_proto)
        row_wrong_cat["id"] = "r4_q2_001622"
        rev_wrong_cat = _make_rev(row_wrong_cat, "accept")
        slots = {
            "r4_q2_001622": {
                "seed_id": "r4_q2_001622",
                "root_id": row_wrong_cat["root_id"],
                "family_id": row_wrong_cat["family_id"],
                "root_fingerprint": row_wrong_cat["root_fingerprint"],
                "track": "context_unit",
                "category": "Generics & Where Constraints",
                "batch_id": 9,
                "model": "deepseek-flash",
            }
        }
        with self.assertRaises(ValueError):
            b9.quality_batch9(
                self.ov8["pairs"]["sft"],
                self.ov8["all_conservative_flags"],
                [row_wrong_cat],
                [rev_wrong_cat],
                expected_slots=slots,
            )

        # Unknown category or mixed-category family -> rejected!
        row_unknown_cat = copy.deepcopy(row_proto)
        row_unknown_cat["category"] = "Invented Category"
        with self.assertRaises(ValueError):
            b9.quality_batch9(
                self.ov8["pairs"]["sft"],
                self.ov8["all_conservative_flags"],
                [row_unknown_cat],
                [_make_rev(row_unknown_cat, "accept")],
            )

        # Astra repro #2a: independently_verified=True with independent_status=indep_compile_error (recomputed sha)
        for bad_patch in (
            {"independent_status": "indep_compile_error"},
            {"independent_verifier": "deepseek-v4-pro"},
            {"train_only": True},
            {"repaired": True},
        ):
            with self.subTest(bad_blind=bad_patch):
                bad_row = copy.deepcopy(row_proto)
                bad_row.update(bad_patch)
                bad_rev = _make_rev(bad_row, "accept")
                with self.assertRaises(ValueError):
                    b9.quality_batch9(
                        self.ov8["pairs"]["sft"],
                        self.ov8["all_conservative_flags"],
                        [bad_row],
                        [bad_rev],
                    )

    def test_failed_blind_verification_requires_indep_verify_charge(self) -> None:
        """Astra repro #2b: failed blind state (like 001501) with only a gen charge MUST fail _check_batch9_calls."""
        b8_ledger = {
            "calls": 10,
            "usd_spent_exact": b9.START,
            "cache_hit_tokens": 0,
            "cache_miss_tokens": 0,
            "completion_tokens": 0,
        }
        gen_cost = dc.estimate_cost_usd("deepseek-flash", 0, 1000, 500, is_off_peak=True)
        ver_cost = dc.estimate_cost_usd("deepseek-flash", 0, 800, 400, is_off_peak=True)
        attempt_failed_blind = {
            "seed_id": "r4_q2_001621",
            "root_id": "root_1621",
            "family_id": "fam_1621",
            "root_fingerprint": "fp_1621",
            "track": "context_unit",
            "category": "Generics & Where Constraints",
            "batch_id": 9,
            "model": "deepseek-flash",
            "status": "pass",
            "repaired": False,
            "repair_attempted": False,
            "independently_verified": False,
            "indep_attempted": True,
            "indep_status": "indep_compile_error",
            "train_only": True,
            "verify_cost_usd": round(ver_cost, 6),
        }
        gen_call = {
            "seed_id": "r4_q2_001621",
            "root_id": "root_1621",
            "model": "deepseek-flash",
            "role": "gen",
            "status": "ok",
            "attempt": 1,
            "is_off_peak": True,
            "cache_hit_tokens": 0,
            "cache_miss_tokens": 1000,
            "completion_tokens": 500,
            "cost_usd": round(gen_cost, 8),
        }
        ver_call = {
            "seed_id": "r4_q2_001621",
            "root_id": "root_1621",
            "model": "deepseek-flash",
            "role": "indep_verify",
            "status": "ok",
            "attempt": 1,
            "is_off_peak": True,
            "cache_hit_tokens": 0,
            "cache_miss_tokens": 800,
            "completion_tokens": 400,
            "cost_usd": round(ver_cost, 8),
        }
        # Only gen charge with matching mock ledger -> MUST FAIL!
        ledger_gen_only = {
            "calls": 11,
            "usd_spent_exact": b9.START + gen_cost,
            "cache_hit_tokens": 0,
            "cache_miss_tokens": 1000,
            "completion_tokens": 500,
        }
        with self.assertRaises(ValueError):
            b9._check_batch9_calls([attempt_failed_blind], [gen_call], b8_ledger, ledger_gen_only)

        # Both gen + indep_verify charges -> PASSES!
        ledger_both = {
            "calls": 12,
            "usd_spent_exact": b9.START + gen_cost + ver_cost,
            "cache_hit_tokens": 0,
            "cache_miss_tokens": 1800,
            "completion_tokens": 900,
        }
        b9._check_batch9_calls([attempt_failed_blind], [gen_call, ver_call], b8_ledger, ledger_both)

    def test_all_affected_swift_assembly_callers_use_named_arguments(self) -> None:
        """AST check ensuring assemble_unit_test_swift uses explicit named arguments in all fixed modules."""
        files = [
            ROOT / "data_gen/round4_batch8.py",
            ROOT / "data_gen/round4_batch8_control.py",
            ROOT / "data_gen/round4_batch9.py",
            ROOT / "data_gen/round4_batch9_control.py",
            ROOT / "data_gen/round4_hardening.py",
        ]
        found_calls = 0
        for path in files:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "assemble_unit_test_swift"
                ):
                    found_calls += 1
                    self.assertEqual(
                        len(node.args),
                        0,
                        f"Positional args found in {path.name}:{node.lineno}; must use named args",
                    )
                    kw_names = {kw.arg for kw in node.keywords}
                    self.assertEqual(
                        kw_names,
                        {"solution", "tests", "context"},
                        f"Expected named args solution/tests/context in {path.name}:{node.lineno}",
                    )
        self.assertGreaterEqual(found_calls, 7)


class TestBatch9DispatchAndBreadthStops(unittest.TestCase):
    def test_duplicate_yield_breadth_and_partial_wave_stops(self) -> None:
        # 1. Partial wave under tight budget: $0.0085 left -> affords 2 roots at $0.0041
        n, stop, term = b9.compute_dispatch_and_stop(
            spent=round(b9.CAP - 0.0085, 9),
            attempted=0,
            duplicates=0,
            net_new_ctx=0,
            net_new_non_generics=0,
            distinct_non_generic_categories=0,
            active_wave_pending_count=12,
            remaining_dispatchable_count=60,
            awaiting_prior_wave=False,
            awaiting_any=False,
            group_size=4,
        )
        self.assertEqual((n, stop, term), (2, None, None))

        # 2. Unaffordable (< $0.0041) -> verification_reserve terminal stop
        n, stop, term = b9.compute_dispatch_and_stop(
            spent=round(b9.CAP - 0.0040, 9),
            attempted=12,
            duplicates=1,
            net_new_ctx=2,
            net_new_non_generics=1,
            distinct_non_generic_categories=1,
            active_wave_pending_count=12,
            remaining_dispatchable_count=48,
            awaiting_prior_wave=False,
            awaiting_any=False,
        )
        self.assertEqual((n, stop, term), (0, "verification_reserve", "verification_reserve"))

        # 3. Duplicate limit >10% at wave 1 (2/12 = 16.7%)
        n, stop, term = b9.compute_dispatch_and_stop(
            spent=b9.START + 0.01,
            attempted=12,
            duplicates=2,
            net_new_ctx=3,
            net_new_non_generics=2,
            distinct_non_generic_categories=2,
            active_wave_pending_count=12,
            remaining_dispatchable_count=48,
            awaiting_prior_wave=False,
            awaiting_any=False,
        )
        self.assertEqual((n, stop, term), (0, "duplicate_limit", "duplicate_limit"))

        # 4. Breadth limit at 24: 4 total gains all from Generics (0 non-generic) -> breadth_limit_non_generic
        n, stop, term = b9.compute_dispatch_and_stop(
            spent=b9.START + 0.02,
            attempted=24,
            duplicates=1,
            net_new_ctx=4,
            net_new_non_generics=0,
            distinct_non_generic_categories=0,
            active_wave_pending_count=12,
            remaining_dispatchable_count=36,
            awaiting_prior_wave=False,
            awaiting_any=False,
        )
        self.assertEqual((n, stop, term), (0, "breadth_limit_non_generic", "breadth_limit_non_generic"))

        # 5. Breadth passes at 24 (2 non-generic gains across 2 categories) -> continues!
        n, stop, term = b9.compute_dispatch_and_stop(
            spent=b9.START + 0.02,
            attempted=24,
            duplicates=2,
            net_new_ctx=3,
            net_new_non_generics=2,
            distinct_non_generic_categories=2,
            active_wave_pending_count=12,
            remaining_dispatchable_count=36,
            awaiting_prior_wave=False,
            awaiting_any=False,
        )
        self.assertEqual((n, stop, term), (4, None, None))

        # 6. Yield limit at 48 (<8% => 3/48 = 6.25%)
        n, stop, term = b9.compute_dispatch_and_stop(
            spent=b9.START + 0.04,
            attempted=48,
            duplicates=4,
            net_new_ctx=3,
            net_new_non_generics=3,
            distinct_non_generic_categories=3,
            active_wave_pending_count=12,
            remaining_dispatchable_count=12,
            awaiting_prior_wave=False,
            awaiting_any=False,
        )
        self.assertEqual((n, stop, term), (0, "yield_limit_context", "yield_limit_context"))

        # 7. Yield limit at 60 (<8% => 4/60 = 6.67%)
        n, stop, term = b9.compute_dispatch_and_stop(
            spent=b9.START + 0.05,
            attempted=60,
            duplicates=6,
            net_new_ctx=4,
            net_new_non_generics=4,
            distinct_non_generic_categories=3,
            active_wave_pending_count=0,
            remaining_dispatchable_count=0,
            awaiting_prior_wave=False,
            awaiting_any=False,
        )
        self.assertEqual((n, stop, term), (0, "yield_limit_context", "yield_limit_context"))

        # 8. Astra repro #3: wave boundary with open reviews and awaiting_prior_wave=False MUST NOT dispatch!
        n, stop, term = b9.compute_dispatch_and_stop(
            spent=b9.START + 0.02,
            attempted=24,
            duplicates=3,
            net_new_ctx=2,
            net_new_non_generics=2,
            distinct_non_generic_categories=2,
            active_wave_pending_count=12,
            remaining_dispatchable_count=36,
            awaiting_prior_wave=False,
            awaiting_any=True,
        )
        self.assertEqual((n, stop, term), (0, "review_pending", None))

        # 9. Breadth thresholds at 36 (need 3 gains across 3 cats) and 48 (need 4 gains across 3 cats)
        self.assertEqual(
            b9.compute_dispatch_and_stop(
                spent=b9.START + 0.03,
                attempted=36,
                duplicates=2,
                net_new_ctx=5,
                net_new_non_generics=3,
                distinct_non_generic_categories=2,  # fails 3-category requirement
                active_wave_pending_count=12,
                remaining_dispatchable_count=24,
                awaiting_prior_wave=False,
                awaiting_any=False,
            ),
            (0, "breadth_limit_non_generic", "breadth_limit_non_generic"),
        )
        self.assertEqual(
            b9.compute_dispatch_and_stop(
                spent=b9.START + 0.04,
                attempted=48,
                duplicates=4,
                net_new_ctx=5,
                net_new_non_generics=3,  # fails 4-gain requirement
                distinct_non_generic_categories=3,
                active_wave_pending_count=12,
                remaining_dispatchable_count=12,
                awaiting_prior_wave=False,
                awaiting_any=False,
            ),
            (0, "breadth_limit_non_generic", "breadth_limit_non_generic"),
        )
        # 48 with 4 non-generic gains across 3 cats and 4/48 >= 8% passes!
        self.assertEqual(
            b9.compute_dispatch_and_stop(
                spent=b9.START + 0.04,
                attempted=48,
                duplicates=4,
                net_new_ctx=4,
                net_new_non_generics=4,
                distinct_non_generic_categories=3,
                active_wave_pending_count=12,
                remaining_dispatchable_count=12,
                awaiting_prior_wave=False,
                awaiting_any=False,
            ),
            (4, None, None),
        )


class _DummyPool:
    def __init__(self, *args, **kwargs) -> None:
        pass

    def __enter__(self) -> "_DummyPool":
        return self

    def __exit__(self, *exc) -> None:
        return None


class _MockBatch9Client:
    def __init__(self, *, max_budget_usd, off_peak_only, budget_state_path, call_log_path, **kwargs):
        self.max_budget_usd = max_budget_usd
        self.budget_state_path = Path(budget_state_path)
        self.call_log_path = Path(call_log_path)
        self._lock = threading.Lock()
        self._ledger = json.loads(self.budget_state_path.read_text(encoding="utf-8"))
        self.usage = type("U", (), {"usd_spent": self._ledger["usd_spent_exact"]})()

    def get_balance(self) -> dict:
        return {"is_available": True, "balance_infos": [{"currency": "USD", "total_balance": "8.68"}]}

    def check_gates(self, additional_reserve_usd: float = 0.0) -> None:
        if self._ledger["usd_spent_exact"] + additional_reserve_usd > self.max_budget_usd + 1e-12:
            raise dc.BudgetExceededError("mock cap")

    def log_call(self, *, seed_id: str, root_id: str, role: str, miss: int, out: int) -> float:
        cost = dc.estimate_cost_usd("deepseek-flash", 0, miss, out, is_off_peak=True)
        entry = {
            "seed_id": seed_id,
            "root_id": root_id,
            "model": "deepseek-flash",
            "role": role,
            "status": "ok",
            "attempt": 1,
            "is_off_peak": True,
            "cache_hit_tokens": 0,
            "cache_miss_tokens": miss,
            "completion_tokens": out,
            "cost_usd": round(cost, 8),
        }
        with self._lock:
            with self.call_log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
            self._ledger["calls"] += 1
            self._ledger["cache_miss_tokens"] += miss
            self._ledger["completion_tokens"] += out
            self._ledger["usd_spent_exact"] = self._ledger["usd_spent_exact"] + cost
            self._ledger["usd_spent"] = round(self._ledger["usd_spent_exact"], 6)
            self.usage.usd_spent = self._ledger["usd_spent_exact"]
            self.budget_state_path.write_text(json.dumps(self._ledger, indent=2) + "\n", encoding="utf-8")
        return cost


class TestBatch9IsolatedLauncherLifecycle(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ov8 = _get_ov8()

    def test_stage_mocked_dispatch_review_restart_interruption_and_sticky_stop(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            stage_dir = Path(td) / "batch9"
            b9.stage_batch9(stage_dir=stage_dir, overlay=self.ov8)
            rep0, awaiting0, group0, all_sft0 = b9.inspect(stage_dir=stage_dir, overlay=self.ov8)
            self.assertEqual(rep0["attempted"], 0)
            self.assertEqual(rep0["remaining"], 60)
            self.assertEqual(rep0["next_dispatch"], 4)
            self.assertEqual(rep0["active_wave"], 1)
            self.assertEqual(len(group0), 4)
            self.assertEqual(awaiting0, {})

            def _mock_worker(item, client, pool, public, prior, current, lock, **kwargs):
                g_cost = client.log_call(seed_id=item.seed_id, root_id=item.root_id, role="gen", miss=1000, out=400)
                if item.seed_id == "r4_q2_001621":
                    v_cost = client.log_call(
                        seed_id=item.seed_id, root_id=item.root_id, role="indep_verify", miss=900, out=300
                    )
                    user_txt = f"Unique mock prompt {item.seed_id} alpha bravo charlie"
                    p_hash = hashlib.sha256(user_txt.encode("utf-8")).hexdigest()[:16]
                    sft = {
                        "id": item.seed_id,
                        "root_id": item.root_id,
                        "family_id": item.family_id,
                        "root_fingerprint": item.root_fingerprint,
                        "queue_version": item.queue_version,
                        "batch_id": 9,
                        "source": f"r4_deepseek_{item.bucket}",
                        "bucket": item.bucket,
                        "track": "context_unit",
                        "category": item.category,
                        "difficulty": item.difficulty,
                        "requested_model": "deepseek-flash",
                        "teacher": "deepseek-flash",
                        "independently_verified": True,
                        "independent_verifier": "deepseek-flash",
                        "independent_status": "indep_pass",
                        "repaired": False,
                        "train_only": False,
                        "system": "sys",
                        "user": user_txt,
                        "context": "struct MockCtx1621 { let x: Int }",
                        "assistant": "```swift\nstruct MockSol1621 { let v = 1 }\n```",
                        "tests": "assert(MockSol1621().v == 1)",
                        "verified": "compile_and_test_deterministic",
                        "prompt_hash": p_hash,
                        "created_utc": "2026-12-12T00:00:00+00:00",
                    }
                    rl = {
                        "id": item.seed_id,
                        "root_id": item.root_id,
                        "family_id": item.family_id,
                        "root_fingerprint": item.root_fingerprint,
                        "queue_version": item.queue_version,
                        "batch_id": 9,
                        "source": f"r4_deepseek_{item.bucket}",
                        "bucket": item.bucket,
                        "track": "context_unit",
                        "category": item.category,
                        "difficulty": item.difficulty,
                        "kind": "unit_assert",
                        "independently_verified": True,
                        "repaired": False,
                        "train_only": False,
                        "system": "sys",
                        "user": sft["user"],
                        "context": sft["context"],
                        "tests": sft["tests"],
                        "pass_marker": "PASS",
                        "prompt_hash": sft["prompt_hash"],
                        "created_utc": sft["created_utc"],
                    }
                    return {
                        "seed_id": item.seed_id,
                        "root_id": item.root_id,
                        "family_id": item.family_id,
                        "root_fingerprint": item.root_fingerprint,
                        "queue_version": item.queue_version,
                        "batch_id": 9,
                        "bucket": item.bucket,
                        "track": "context_unit",
                        "category": item.category,
                        "difficulty": item.difficulty,
                        "requested_model": "deepseek-flash",
                        "model": "deepseek-flash",
                        "status": "pass",
                        "repaired": False,
                        "repair_attempted": False,
                        "independently_verified": True,
                        "indep_attempted": True,
                        "indep_status": "indep_pass",
                        "train_only": False,
                        "cost_usd": round(g_cost + v_cost, 6),
                        "gen_cost_usd": round(g_cost, 6),
                        "repair_cost_usd": 0.0,
                        "verify_cost_usd": round(v_cost, 6),
                        "sft": sft,
                        "rl": rl,
                    }
                return {
                    "seed_id": item.seed_id,
                    "root_id": item.root_id,
                    "family_id": item.family_id,
                    "root_fingerprint": item.root_fingerprint,
                    "queue_version": item.queue_version,
                    "batch_id": 9,
                    "bucket": item.bucket,
                    "track": "context_unit",
                    "category": item.category,
                    "difficulty": item.difficulty,
                    "requested_model": "deepseek-flash",
                    "model": "deepseek-flash",
                    "status": "compile_fail",
                    "repaired": False,
                    "repair_attempted": False,
                    "independently_verified": False,
                    "indep_attempted": False,
                    "cost_usd": round(g_cost, 6),
                    "gen_cost_usd": round(g_cost, 6),
                    "repair_cost_usd": 0.0,
                    "verify_cost_usd": 0.0,
                }

            # Dispatch 3 groups of 4 to finish Wave 1 (12 attempts)
            for expected_wave_rem in (12, 8, 4):
                rep, _, grp, sft_all = b9.inspect(stage_dir=stage_dir, overlay=self.ov8)
                self.assertEqual(rep["wave_pending"], expected_wave_rem)
                self.assertEqual(len(grp), 4)
                b9.generate(
                    b9.BASE,
                    stage_dir,
                    grp,
                    sft_all,
                    client_factory=_MockBatch9Client,
                    pool_factory=_DummyPool,
                    off_peak_check=lambda: (True, "mock_off_peak"),
                    swift_version_check=lambda **kw: "Swift version 6.4.2",
                    worker_fn=_mock_worker,
                )

            # At Wave 1 boundary with 1 awaiting review -> MUST block Wave 2!
            rep_w1, awaiting_w1, grp_w1, _ = b9.inspect(stage_dir=stage_dir, overlay=self.ov8)
            self.assertEqual(rep_w1["attempted"], 12)
            self.assertEqual(rep_w1["stop_reason"], "review_pending")
            self.assertEqual(rep_w1["next_dispatch"], 0)
            self.assertEqual(grp_w1, [])
            self.assertEqual(sorted(awaiting_w1), ["r4_q2_001621"])

            # Leftover in-flight marker (interrupted write) -> MUST fail closed on restart!
            marker = stage_dir / b9.MARKER_FILE
            marker.write_text('["r4_q2_001633"]', encoding="utf-8")
            with self.assertRaises(ValueError):
                b9.inspect(stage_dir=stage_dir, overlay=self.ov8)
            marker.unlink()

            # Complete review with mocked 2x probe -> unlocks Wave 2!
            plan = {
                "r4_q2_001621": {
                    "note": "Verified clean boundaries.",
                    "probe": 'assert(MockSol1621().v == 1)\nprint("ok_1621")',
                    "expected_stdout": "ok_1621",
                    "decision": "accept",
                }
            }
            b9.review(
                stage_dir,
                awaiting_w1,
                plan,
                pool_factory=_DummyPool,
                probe_runner=lambda pool, ctx, sol, probe: ("pass", ["ok_1621", "ok_1621"], ""),
            )
            rep_w2, awaiting_w2, grp_w2, _ = b9.inspect(stage_dir=stage_dir, overlay=self.ov8)
            self.assertEqual(awaiting_w2, {})
            self.assertEqual(rep_w2["net_new_context_families"], 1)
            self.assertEqual(rep_w2["breadth"]["net_new_generics"], 1)
            self.assertEqual(rep_w2["active_wave"], 2)
            self.assertEqual(rep_w2["next_dispatch"], 4)
            self.assertEqual(grp_w2[0].seed_id, "r4_q2_001633")

            # Sticky stop persistence blocks further dispatch even when budget and wave remain
            b9._record_tripped_stop(stage_dir, "breadth_limit_non_generic", rep_w2)
            rep_stopped, _, grp_stopped, _ = b9.inspect(stage_dir=stage_dir, overlay=self.ov8)
            self.assertEqual(rep_stopped["stop_reason"], "breadth_limit_non_generic")
            self.assertEqual(rep_stopped["tripped_stop"], "breadth_limit_non_generic")
            self.assertEqual(rep_stopped["next_dispatch"], 0)
            self.assertEqual(grp_stopped, [])

            # Repeated seed_id in state -> fail closed
            state_path = stage_dir / b9.STATE_FILE
            first_line = state_path.read_text(encoding="utf-8").splitlines()[0]
            with state_path.open("a", encoding="utf-8") as f:
                f.write(first_line + "\n")
            with self.assertRaises(ValueError):
                b9.inspect(stage_dir=stage_dir, overlay=self.ov8)


class TestBatch9ControlAndCatalogPins(unittest.TestCase):
    def test_live_checkpoint8_control_and_batch9_catalog_pins(self) -> None:
        ov8 = _get_ov8()
        self.assertEqual(ov8["checkpoint8_snapshot"]["verified_files"], 21)
        self.assertEqual(ov8["checkpoint8_snapshot"]["manifest_sha256"], b9c.SNAP8_MANIFEST_SHA256)
        self.assertEqual(ov8["conservative"]["eligible"], {"algo_unit": 75, "context_unit": 49})
        self.assertEqual(ov8["filtered_conservative_counts"], {"sft": 236, "rl": 236, "repairs": 31})

        self.assertEqual(file_sha256(b9p.BATCH9_OPERATIONS), b9.CATALOG_SHA256)
        self.assertEqual(b9.verify_pinned_prompts(), b9p.prompt_version_hashes())
        flat = b9p.validate_batch9_catalog(b9p.BATCH9_OPERATIONS)
        self.assertEqual(len(flat), 60)
        self.assertEqual(
            b9p.extract_declared_type_names("struct Foo {} protocol Bar {} enum Baz {}"),
            {"Foo", "Bar", "Baz"},
        )


if __name__ == "__main__":
    unittest.main()
