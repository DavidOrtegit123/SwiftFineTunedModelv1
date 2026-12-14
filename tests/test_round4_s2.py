"""Unit tests for Round 4 §2 DeepSeek budget reservation, persistence, and synthesis helpers."""

from __future__ import annotations

import json
import shutil
from types import SimpleNamespace
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from data_gen.deepseek_client import (
    BudgetExceededError,
    DeepSeekClient,
    ModelBudgetExceededError,
    estimate_worst_case_request_cost_usd,
)
from data_gen.round4_deepseek_synth import (
    assert_not_pilot_report_path,
    batch2_spend_cap,
    batch3_spend_cap,
    batch4_spend_cap,
    _Batch4Client,
    _check_batch_calls,
    main,
    _run_continuation,
    build_pilot_report,
    build_r4_curriculum,
    evaluate_checkpoint_and_build_continuation_report,
    load_prior_v3_index,
    render_continuation_report_md,
    render_pilot_report_md,
    select_model_for_seed,
)
from data_gen.round4_lineage import (
    LineageValidationError,
    reconstruct_and_snapshot_pilot,
    verify_checkpoint2,
    verify_checkpoint3,
    validate_record_lineage_strict,
)
from data_gen.round4_queue import (
    BATCH3_OPERATIONS,
    BATCH3_QUEUE,
    BATCH4_QUEUE,
    BATCH4_OPERATIONS,
    batch4_queue,
    DEFAULT_CATEGORY_WEIGHTS,
    batch3_queue,
    build_queue_user_prompt,
    compute_rebalanced_bucket_weights,
    compute_root_fingerprint,
    operation_key,
    expand_root_queue,
    load_pending_queue_items,
)
from data_gen.round4_split import SplitManifestError, cluster_candidate_families


class _FakeResponse:
    def __init__(self, payload: dict) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *args) -> None:
        return None


def _mock_payload(prompt_toks: int = 300, hit_toks: int = 200, comp_toks: int = 1000) -> dict:
    # prompt_toks must stay within validate_raw_usage's request bound for the short test
    # messages (framed bytes + slack, about 395), or the fail-closed validator rejects it.
    return {
        "choices": [{"message": {"content": "ok"}}],
        "usage": {
            "prompt_tokens": prompt_toks,
            "prompt_cache_hit_tokens": hit_toks,
            "prompt_cache_miss_tokens": prompt_toks - hit_toks,
            "completion_tokens": comp_toks,
        },
    }


class TestRound4S2BudgetAndSynth(unittest.TestCase):
    def test_in_flight_budget_reservation_blocks_concurrent_overshoot(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            msgs = [{"role": "user", "content": "hello swift"}]
            wc = estimate_worst_case_request_cost_usd("deepseek-v4-pro", msgs, 2000, is_off_peak=True)
            self.assertGreater(wc, 0.003)

            client = DeepSeekClient(
                max_budget_usd=wc * 1.5,
                off_peak_only=False,
                budget_state_path=tmp_path / "budget.json",
                api_key="test-key",
            )

            entered = threading.Event()
            release = threading.Event()

            def slow_urlopen(*args, **kwargs):
                entered.set()
                release.wait(timeout=5)
                return _FakeResponse(_mock_payload())

            results: list[str] = []

            def worker_a() -> None:
                content, _ = client.chat(model="deepseek-v4-pro", messages=msgs, max_tokens=2000)
                results.append(content)

            with patch("urllib.request.urlopen", side_effect=slow_urlopen), \
                 patch("data_gen.deepseek_client.is_off_peak_utc", return_value=(True, "mock off-peak")):
                t = threading.Thread(target=worker_a)
                t.start()
                self.assertTrue(entered.wait(timeout=2))
                self.assertGreaterEqual(client.reserved_usd, wc * 0.99)

                with self.assertRaises(BudgetExceededError):
                    client.chat(model="deepseek-v4-pro", messages=msgs, max_tokens=2000)

                release.set()
                t.join(timeout=5)

            self.assertEqual(results, ["ok"])
            self.assertAlmostEqual(client.reserved_usd, 0.0, places=9)
            self.assertEqual(client.usage.calls, 1)
            self.assertTrue((tmp_path / "budget.json").exists())

    def test_budget_persists_across_restarts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            state_file = Path(td) / "r4_budget_state.json"
            msgs = [{"role": "user", "content": "test persistence"}]
            c1 = DeepSeekClient(
                max_budget_usd=1.00,
                off_peak_only=False,
                budget_state_path=state_file,
                api_key="test-key",
            )
            with patch("urllib.request.urlopen", return_value=_FakeResponse(_mock_payload(300, 200, 1500))), \
                 patch("data_gen.deepseek_client.is_off_peak_utc", return_value=(True, "mock off-peak")):
                c1.chat(model="deepseek-v4-pro", messages=msgs, max_tokens=2000)

            spent_1 = c1.usage.usd_spent
            self.assertGreater(spent_1, 0.0)

            c2 = DeepSeekClient(
                max_budget_usd=spent_1,
                off_peak_only=False,
                budget_state_path=state_file,
                api_key="test-key",
            )
            self.assertAlmostEqual(c2.usage.usd_spent, spent_1, places=6)
            self.assertEqual(c2.usage.calls, 1)
            with patch("data_gen.deepseek_client.is_off_peak_utc", return_value=(True, "mock off-peak")):
                with self.assertRaises(BudgetExceededError):
                    c2.chat(model="deepseek-flash", messages=msgs, max_tokens=500)

    def test_reservation_released_on_network_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            msgs = [{"role": "user", "content": "fail test"}]
            client = DeepSeekClient(
                max_budget_usd=1.00,
                off_peak_only=False,
                budget_state_path=Path(td) / "budget.json",
                api_key="test-key",
            )
            with patch("urllib.request.urlopen", side_effect=RuntimeError("boom")), \
                 patch("data_gen.deepseek_client.is_off_peak_utc", return_value=(True, "mock off-peak")), \
                 patch("time.sleep"):
                with self.assertRaises(RuntimeError):
                    client.chat(model="deepseek-flash", messages=msgs, max_tokens=500, retries=1)
            self.assertAlmostEqual(client.reserved_usd, 0.0, places=9)
            self.assertEqual(client.usage.usd_spent, 0.0)

    def test_curriculum_interleaving_and_model_routing(self) -> None:
        specs = build_r4_curriculum(n_per_bucket=12, seed=202604)
        self.assertEqual(len(specs), 36)
        self.assertEqual(
            [s.bucket for s in specs[:6]],
            [
                "ctx_decl_protocols_codable",
                "ctx_idioms_concurrency",
                "algo_boundaries",
                "ctx_decl_protocols_codable",
                "ctx_idioms_concurrency",
                "algo_boundaries",
            ],
        )
        self.assertEqual(select_model_for_seed("ctx_decl_protocols_codable", "hard"), "deepseek-v4-pro")
        self.assertEqual(select_model_for_seed("ctx_decl_protocols_codable", "easy"), "deepseek-flash")
        self.assertEqual(select_model_for_seed("ctx_idioms_concurrency", "hard"), "deepseek-v4-pro")
        self.assertEqual(select_model_for_seed("ctx_idioms_concurrency", "medium"), "deepseek-flash")
        self.assertEqual(select_model_for_seed("algo_boundaries", "hard"), "deepseek-flash")

    def test_pilot_report_math_and_markdown(self) -> None:
        state = [
            {
                "seed_id": "r4_b1_0000",
                "bucket": "ctx_decl_protocols_codable",
                "track": "context_unit",
                "category": "Foundation & Codable Interop",
                "model": "deepseek-v4-pro",
                "status": "pass",
                "repaired": False,
                "repair_attempted": False,
                "independently_verified": True,
                "indep_attempted": True,
                "cost_usd": 0.004,
            },
            {
                "seed_id": "r4_b2_0000",
                "bucket": "ctx_idioms_concurrency",
                "track": "context_unit",
                "category": "Unicode, String.Index & Parsing",
                "model": "deepseek-flash",
                "status": "pass",
                "repaired": True,
                "repair_attempted": True,
                "independently_verified": False,
                "indep_attempted": False,
                "cost_usd": 0.002,
            },
            {
                "seed_id": "r4_b3_0000",
                "bucket": "algo_boundaries",
                "track": "algo_unit",
                "category": "Boundary & Edge-Case Arrays/Strings",
                "model": "deepseek-flash",
                "status": "sol_compile_error",
                "repaired": False,
                "repair_attempted": True,
                "independently_verified": False,
                "indep_attempted": False,
                "cost_usd": 0.002,
            },
        ]
        sft = [
            {"id": "r4_b1_0000", "independently_verified": True},
            {"id": "r4_b2_0000", "independently_verified": False},
        ]
        report = build_pilot_report(
            state,
            sft,
            sft,
            [{"id": "r4_b2_0000_repair1"}],
            stop_reason="BudgetExceededError",
            elapsed_min=1.5,
            max_budget_usd=1.0,
            session_usage={"calls": 5, "usd_spent": 0.008},
            balance_before={},
            balance_after={},
        )
        s = report["summary"]
        self.assertEqual(s["total_attempted"], 3)
        self.assertEqual(s["unique_verified_retained"], 2)
        self.assertEqual(s["rejected"], 1)
        self.assertEqual(s["independently_verified"], 1)
        self.assertAlmostEqual(s["repair_yield"], 0.5)
        self.assertAlmostEqual(s["usd_per_retained_task"], 0.004)
        self.assertEqual(s["projected_total_retained_at_5usd"], 1250)

        md = render_pilot_report_md(report)
        self.assertIn("Round 4 §2 DeepSeek Synthesis Pilot Report", md)
        self.assertIn("ctx_decl_protocols_codable", md)

    def test_load_prior_v3_index_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError):
                load_prior_v3_index({"missing": Path(td) / "does_not_exist.jsonl"})

    def test_pilot_reconstruction_75_families_26_eligible_and_mixed_exclusion(self) -> None:
        audit_path = Path("data/synth/round4/pilot_snapshot/r4_pilot_family_audit_v1.json")
        if not audit_path.exists():
            self.skipTest("Pilot snapshot not present in workspace")
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        self.assertEqual(audit["raw_state_rows"], 519)
        self.assertEqual(audit["reconstructed_lineage_rows"], 519)
        self.assertEqual(audit["mismatches"], 0)
        self.assertEqual(audit["attempted_pilot_roots"], 104)
        self.assertEqual(audit["retained_sft_rows"], 93)
        self.assertEqual(audit["retained_rl_rows"], 93)
        self.assertEqual(audit["repair_pair_rows"], 31)
        self.assertEqual(audit["total_families"], 75)
        self.assertEqual(audit["eligible_families"], 26)
        self.assertEqual(audit["eligible_by_track"], {"context_unit": 17, "algo_unit": 9})
        self.assertEqual(audit["multi_member_families"], 17)
        self.assertEqual(audit["mixed_eligibility_families"], 9)
        self.assertEqual(audit["cross_topic_merges"], [])
        self.assertEqual(audit["public_eval_overlaps"], 0)
        self.assertEqual(audit["prior_v3_overlaps"], 0)

    def test_mixed_family_exclusion_and_fail_closed_lineage(self) -> None:
        fp = compute_root_fingerprint(
            track="algo_unit",
            category="Boundary & Edge-Case Arrays/Strings",
            operation="op_x",
            input_structure="struct_x",
            behavioral_contract="contract_x",
        )
        rid, fid = f"root_{fp[:16]}", f"fam_{fp[:16]}"
        clean_row = {
            "id": "r4_q2_000001",
            "root_id": rid,
            "family_id": fid,
            "root_fingerprint": fp,
            "track": "algo_unit",
            "category": "Boundary & Edge-Case Arrays/Strings",
            "independently_verified": True,
            "repaired": False,
            "train_only": False,
            "user": "Implement fooA(x: [Int]) -> Int",
            "assistant": "```swift\nfunc fooA(_ x: [Int]) -> Int { return x.count }\n```",
            "tests": "assert(fooA([1]) == 1)",
        }
        repaired_sibling = {
            "id": "r4_q2_000002",
            "root_id": rid,
            "family_id": fid,
            "root_fingerprint": fp,
            "track": "algo_unit",
            "category": "Boundary & Edge-Case Arrays/Strings",
            "independently_verified": False,
            "repaired": True,
            "train_only": True,
            "user": "Implement fooB(x: [Int]) -> Int",
            "assistant": "```swift\nfunc fooB(_ x: [Int]) -> Int { return x.count + 1 }\n```",
            "tests": "assert(fooB([1]) == 2)",
        }
        fams = cluster_candidate_families([clean_row, repaired_sibling], strict_lineage=True)
        self.assertEqual(len(fams), 1)
        self.assertFalse(fams[0]["eligible_for_holdout"])

        # Fail closed on missing lineage or verification flags
        missing_root = dict(clean_row)
        missing_root.pop("root_id")
        with self.assertRaises(LineageValidationError):
            validate_record_lineage_strict(missing_root)
        with self.assertRaises(SplitManifestError):
            cluster_candidate_families([missing_root], strict_lineage=True)

        missing_flag = dict(clean_row)
        missing_flag.pop("independently_verified")
        with self.assertRaises(LineageValidationError):
            validate_record_lineage_strict(missing_flag)
        with self.assertRaises(SplitManifestError):
            cluster_candidate_families([missing_flag], strict_lineage=True)

        inconsistent = dict(clean_row, repaired=True, train_only=False)
        with self.assertRaises(LineageValidationError):
            validate_record_lineage_strict(inconsistent)

    def test_queue_stable_ids_after_expansion_restart_without_replay_and_exhaustion(self) -> None:
        pilot_roots = Path("data/synth/round4/r4_pilot_roots_v1.json")
        if not pilot_roots.exists():
            self.skipTest("Pilot roots file not present")
        with tempfile.TemporaryDirectory() as td:
            qpath = Path(td) / "r4_root_queue.jsonl"
            s1 = expand_root_queue(qpath, reconstruct_batch1=True, batch_size=500, seed=20260402, pilot_roots_path=pilot_roots)
            self.assertEqual(s1["added_roots"], 500)
            self.assertEqual(s1["by_bucket"], {
                "algo_boundaries": 225,
                "ctx_decl_protocols_codable": 150,
                "ctx_idioms_concurrency": 125,
            })
            self.assertEqual(len(s1["by_category"]), 12)

            with qpath.open(encoding="utf-8") as fq:
                batch1_lines = [json.loads(l) for l in fq if l.strip()]
            batch1_ids = [(r["seed_id"], r["root_id"], r["root_fingerprint"]) for r in batch1_lines]

            # All algo and medium items must be on Flash; hard supplied-context randomized across Pro & Flash
            for r in batch1_lines:
                if r["bucket"] == "algo_boundaries" or r["difficulty"] == "medium":
                    self.assertEqual(r["model"], "deepseek-flash")
            hard_ctx_models = {
                r["model"] for r in batch1_lines if r["track"] == "context_unit" and r["difficulty"] == "hard"
            }
            self.assertEqual(hard_ctx_models, {"deepseek-flash", "deepseek-v4-pro"})

            # Append batch 2 (500 more fresh roots) -> batch 1 IDs & order stay 100% immutable!
            s2 = expand_root_queue(qpath, batch_size=500, seed=20260402, pilot_roots_path=pilot_roots)
            self.assertEqual(s2["added_roots"], 500)
            self.assertEqual(s2["total_queue_roots"], 1000)

            with qpath.open(encoding="utf-8") as fq:
                all_lines = [json.loads(l) for l in fq if l.strip()]
            self.assertEqual(len(all_lines), 1000)
            self.assertEqual(
                [(r["seed_id"], r["root_id"], r["root_fingerprint"]) for r in all_lines[:500]],
                batch1_ids,
            )
            self.assertEqual(s2["by_model"], {"deepseek-flash": 500})
            self.assertEqual(s2["by_bucket"], {
                "algo_boundaries": 185, "ctx_decl_protocols_codable": 175, "ctx_idioms_concurrency": 140,
            })
            self.assertEqual(len(s2["by_category"]), 12)
            old_ops = {operation_key(r["operation"]) for r in all_lines[:500]}
            new_ops = {operation_key(r["operation"]) for r in all_lines[500:]}
            self.assertEqual(len(new_ops), 500)
            self.assertFalse(old_ops & new_ops)
            original = qpath.read_bytes()
            with self.assertRaisesRegex(RuntimeError, "Insufficient fresh roots"):
                expand_root_queue(qpath, batch_size=1, pilot_roots_path=pilot_roots)
            self.assertEqual(original, qpath.read_bytes())
            # Zero duplicate roots across all 1000 entries
            self.assertEqual(len({r["root_id"] for r in all_lines}), 1000)
            self.assertEqual(len({r["root_fingerprint"] for r in all_lines}), 1000)

            # Restart without replay: mark first 300 attempted -> only remaining 700 returned
            done_seeds = {r["seed_id"] for r in all_lines[:300]}
            pending = load_pending_queue_items(qpath, attempted_seed_ids=done_seeds, pilot_roots_path=pilot_roots)
            self.assertEqual(len(pending), 700)
            self.assertTrue(all(it.seed_id not in done_seeds for it in pending))

            # Exhaustion without wrapping: mark all 1000 attempted -> returns []
            all_roots = {r["root_id"] for r in all_lines}
            exhausted = load_pending_queue_items(qpath, attempted_root_ids=all_roots, pilot_roots_path=pilot_roots)
            self.assertEqual(exhausted, [])

    def test_batch2_attempt_allocation_and_cap(self) -> None:
        weights = compute_rebalanced_bucket_weights(
            context_eligible_families=37, algo_eligible_families=33,
            context_elig_per_attempt=13/219, algo_elig_per_attempt=24/225,
        )
        self.assertAlmostEqual(weights["algo_boundaries"], 0.3718)
        self.assertAlmostEqual(batch2_spend_cap(1.48668, 5, 0.50), 1.98668)
        self.assertEqual(batch2_spend_cap(4.85, 5, 0.50), 5)
        for limit, increment in [(5, 0), (5, 0.51), (6, 0.5), (5, float("nan"))]:
            with self.assertRaises(ValueError):
                batch2_spend_cap(1.48668, limit, increment)

    def test_batch2_resume_with_mocked_calls(self) -> None:
        source = Path("data/synth/round4")
        snap = source / "checkpoint1_snapshot"
        if not snap.exists():
            self.skipTest("Checkpoint 1 snapshot unavailable")
        module = "data_gen.round4_deepseek_synth"
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            shutil.copytree(snap, tmp / snap.name)
            for path in snap.iterdir():
                shutil.copyfile(path, tmp / path.name)
            for name in ("r4_pilot_reconciled_sft.jsonl", "r4_pilot_roots_v1.json"):
                shutil.copyfile(source / name, tmp / name)
            q = tmp / "r4_root_queue.jsonl"
            expand_root_queue(q, batch_size=2, pilot_roots_path=tmp / "r4_pilot_roots_v1.json")
            args = SimpleNamespace(
                batch=2, report_md=tmp / "round4_s2_batch2_report.md", out_dir=tmp, queue_path=q, api_workers=1, swift_workers=1,
                max_repairs=0, verifier_model="deepseek-flash", disable_independent_verify=False,
                pro_incremental_cap_usd=0, model_flash="deepseek-flash", margin_minutes=5,
                max_budget_usd=5, checkpoint_increment_usd=0.5, flash_verify_reserve_usd=0.5,
                no_pro_fallback_to_flash=False,
            )
            ledger, log = tmp / "r4_budget_state.json", tmp / "r4_call_log.jsonl"
            def run():
                _run_continuation(args, budget_state_path=ledger, call_log_path=log)

            balance = {"is_available": True, "balance_infos": [{"currency": "USD", "total_balance": "9"}]}
            with (
                patch(f"{module}.CompilePool"),
                patch(f"{module}.HeldOutDedup"),
                patch(f"{module}.load_prior_v3_index"),
                patch("data_gen.deepseek_client.load_api_key", return_value="mock"),
                patch("data_gen.deepseek_client.is_off_peak_utc", return_value=(True, "mock")),
                patch.object(DeepSeekClient, "get_balance", return_value=balance),
                patch("urllib.request.urlopen", return_value=_FakeResponse(_mock_payload())) as http,
                patch("builtins.print"),
            ):
                args.max_repairs = 1
                with self.assertRaises(SystemExit):
                    run()
                http.assert_not_called()
                args.max_repairs = 0
                # Interrupt after the first attempt, then resume without replenishing the cap.
                original_chat = DeepSeekClient.chat
                def interrupt_second(client, **kwargs):
                    if http.call_count == 1:
                        raise BudgetExceededError("simulated stop")
                    return original_chat(client, **kwargs)
                with patch.object(DeepSeekClient, "chat", interrupt_second):
                    run()
                initial_cap = json.loads(ledger.read_text())["max_budget_usd"]
                self.assertEqual(http.call_count, 1)
                run()
                self.assertEqual(json.loads(ledger.read_text())["max_budget_usd"], initial_cap)
                run()
                self.assertEqual(http.call_count, 2)
                # Mock content isn't a task. Two rejected attempts, zero gains, no old duplicates.
                report = json.loads((tmp / "r4_batch2_report.json").read_text())
                self.assertEqual(report["continuation_summary"]["attempted"], 2)
                self.assertEqual(report["checkpoint_gate"]["net_new_eligible_families"], 0)
                self.assertEqual(report["checkpoint_gate"]["new_r4_dup_drops"], 0)
                self.assertEqual(report["family_totals"]["combined_eligible_families"], 70)
                self.assertFalse(report["checkpoint_gate"]["passed"])
                self.assertEqual(report["continuation_summary"]["state_statuses"], {"parse_fail": 2})
                expand_root_queue(q, batch_size=1, pilot_roots_path=tmp / "r4_pilot_roots_v1.json")
                # A third batch cannot run under Batch 2 authority.
                with self.assertRaises(SystemExit):
                    run()
                self.assertEqual(http.call_count, 2)
                self.assertEqual((tmp / "r4_continuation_report.md").read_bytes(),
                                 (snap / "r4_continuation_report.md").read_bytes())

    def test_batch4_bounds_and_approval(self):
        start = 1.9594209860000027
        self.assertEqual(batch4_spend_cap(start, 5, .05), 2.009420986)
        self.assertEqual(batch4_spend_cap(start, 2, .05), 2)
        for base, inc in [(start, .051), (start, 0), (start, float("nan")), (start + .01, .05)]:
            with self.assertRaises(ValueError):
                batch4_spend_cap(base, 5, inc)
        catalog = json.loads(BATCH4_OPERATIONS.read_bytes())
        self.assertEqual(sorted(sum(map(len, g.values())) for g in catalog.values()), [8, 20, 20])
        with patch("data_gen.round4_deepseek_synth.swift_version") as swift:
            for args in [[], ["--authorize-paid-batch3"], ["--authorize-paid-continuation"],
                         ["--authorize-paid-batch4", "--authorize-paid-batch3"],
                         ["--authorize-paid-batch4", "--mode", "pilot"]]:
                with patch("sys.argv", ["synth", "--batch", "4", *args]), self.assertRaises(SystemExit):
                    main()
            swift.assert_not_called()
        client = _Batch4Client(api_key="mock")
        with patch("urllib.request.urlopen") as http:
            with self.assertRaises(BudgetExceededError):
                client.chat(model="deepseek-flash", role="gen", messages=[{"content": "é" * 3000}],
                            max_tokens=2000)
            http.assert_not_called()

    def test_batch4_wave_stop_and_restart(self):
        module = "data_gen.round4_deepseek_synth"
        source = Path("data/synth/round4")
        snap = source / "checkpoint3_snapshot"
        if not snap.is_dir():
            self.skipTest("Local checkpoint 3 unavailable")
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            shutil.copytree(snap, tmp / snap.name)
            for name in json.loads((snap / "sha256.json").read_bytes()):
                shutil.copyfile(snap / name, tmp / name)
            for name in ("r4_pilot_reconciled_sft.jsonl", "r4_pilot_roots_v1.json"):
                shutil.copyfile(source / name, tmp / name)
            verify_checkpoint3(tmp)
            info = batch4_queue(tmp, stage=True)
            self.assertEqual(info["by_track"], {"algo_unit": 48})
            self.assertEqual(info["by_model"], {"deepseek-flash": 48})
            q = tmp / BATCH4_QUEUE
            original = q.read_bytes()
            self.assertTrue(original.startswith((snap / BATCH3_QUEUE).read_bytes()))
            q.write_bytes(original.replace(b"001248", b"001247"))
            with self.assertRaises(ValueError):
                batch4_queue(tmp)
            q.write_bytes(original)
            batch4_queue(tmp, stage=True)
            self.assertEqual(q.read_bytes(), original)
            output = tmp / "round4_s2_batch4_report.md"
            flags = ["synth", "--batch", "4", "--authorize-paid-batch4", "--out-dir", td,
                     "--report-md", str(output), "--api-workers", "1"]
            def run(*extra):
                with patch("sys.argv", [*flags, *extra]):
                    main()

            payload = _mock_payload()
            payload["choices"][0]["message"]["content"] = "mock\nresponse"
            fixtures = [(f"mock {word}", "", word, word + "Marker", word + "Checks")
                        for word in ("obsidian", "sapphire", "amethyst", "peridot")]
            balance = {"is_available": True, "balance_infos": [{"currency": "USD", "total_balance": "9"}]}
            with (
                patch(f"{module}.CompilePool"), patch(f"{module}.swift_version"),
                patch(f"{module}.is_off_peak_utc", return_value=(True, "mock")),
                patch(f"{module}.HeldOutDedup") as public, patch(f"{module}.load_prior_v3_index") as prior,
                patch(f"{module}.parse_five_sections", side_effect=[None] + fixtures + [None] * 43),
                patch(f"{module}.verify_in_docker_deterministic", return_value=(True, "ok", "")),
                patch("data_gen.deepseek_client.load_api_key", return_value="mock"),
                patch("data_gen.deepseek_client.is_off_peak_utc", return_value=(True, "mock")),
                patch.object(DeepSeekClient, "get_balance", return_value=balance) as funds,
                patch("urllib.request.urlopen", return_value=_FakeResponse(payload)) as http,
                patch("builtins.print"),
            ):
                public.return_value.check.return_value = (False, "")
                prior.return_value.check_record.return_value = (False, "")
                for invalid in (["--max-repairs", "1"], ["--disable-independent-verify"],
                                ["--report-md", str(tmp / "round4_s2_batch3_report.md")],
                                ["--queue-path", str(tmp / BATCH3_QUEUE)], ["--checkpoint-increment-usd", ".003"]):
                    with self.assertRaises(SystemExit):
                        run(*invalid)
                funds.assert_not_called()
                # Limit the first invocation to one root with room for a blind check.
                run("--checkpoint-increment-usd", ".0042")
                self.assertEqual(http.call_count, 1)
                run()
                report = json.loads((tmp / "r4_batch4_report.json").read_bytes())
                self.assertEqual(report["stop_reason"], "track_targets_met")
                self.assertEqual(report["family_totals"]["net_new_eligible_by_track"],
                                 {"algo_unit": 4, "context_unit": 0})
                self.assertTrue(report["checkpoint_gate"]["passed"])
                self.assertEqual(report["budget"]["effective_cap_usd"], 2.009420986)
                self.assertEqual(report["continuation_summary"]["attempted"], 13)
                before = output.read_bytes()
                funds.reset_mock()
                run()
                funds.assert_not_called()
                self.assertEqual(output.read_bytes(), before)
                self.assertEqual(http.call_count, 17)
                calls = (tmp / "r4_call_log.jsonl").read_bytes().splitlines()[-17:]
                self.assertEqual([c["seed_id"] for c in map(json.loads, calls) if c["role"] == "gen"],
                                 [f"r4_q2_{n:06}" for n in range(1201, 1214)])
                verify_checkpoint3(tmp, resuming=True)

    def test_batch3_requires_separate_cli_approval(self) -> None:
        with (patch("data_gen.round4_deepseek_synth.swift_version") as swift,
              patch("data_gen.round4_deepseek_synth.DeepSeekClient") as client):
            for flags in (["--batch", "3"], ["--batch", "3", "--authorize-paid-continuation"],
                          ["--authorize-paid-batch3"], ["--mode", "pilot", "--batch", "3"]):
                with patch("sys.argv", ["synth", *flags]), self.assertRaises(SystemExit):
                    main()
            swift.assert_not_called()
            client.assert_not_called()

    def test_batch3_catalog_counts_without_local_checkpoint(self) -> None:
        catalog = json.loads(BATCH3_OPERATIONS.read_bytes())
        counts = {cat: sum(map(len, groups.values())) for cat, groups in catalog.items()}
        self.assertEqual(len(counts), 12)
        self.assertEqual({bucket: sum(counts[c] for c in categories)
                          for bucket, categories in DEFAULT_CATEGORY_WEIGHTS.items()},
                         {"algo_boundaries": 150, "ctx_decl_protocols_codable": 27,
                          "ctx_idioms_concurrency": 23})
        keys = [operation_key(op) for groups in catalog.values() for ops in groups.values() for op in ops]
        self.assertEqual(len(set(keys)), 200)

    def test_batch3_cap_and_ledger(self) -> None:
        start = 1.8267110360000016
        self.assertEqual(batch3_spend_cap(start, 5, .20), 2.026711036)
        self.assertEqual(batch3_spend_cap(start, 2, .20), 2)
        for prior, limit, increment in [(start, 5, 0), (start, 5, .201), (start, 6, .2),
                                        (start, 5, float("nan")), (start + .01, 5, .2)]:
            with self.assertRaises(ValueError):
                batch3_spend_cap(prior, limit, increment)
        checkpoint = {"calls": 1934, "usd_spent_exact": start}
        state = [dict(batch_id=3, seed_id="seed", root_id="root", independently_verified=False,
                      status="parse_fail")]
        call = dict(seed_id="seed", root_id="root", role="gen", model="deepseek-flash", is_off_peak=True,
                    cache_hit_tokens=0, cache_miss_tokens=0, completion_tokens=1000, cost_usd=.0006)
        ledger = dict(calls=1935, usd_spent_exact=start + .0006)
        _check_batch_calls(state, [call], checkpoint, ledger)
        for calls, current in [([call], checkpoint), ([call, call], ledger), ([], checkpoint),
                               ([dict(call, model="deepseek-v4-pro")], ledger),
                               ([dict(call, role="repair")], ledger),
                               ([dict(call, cost_usd=0)], ledger),
                               ([dict(call, seed_id="unknown")], ledger)]:
            with self.assertRaises(SystemExit):
                _check_batch_calls(state, calls, checkpoint, current)

    def _copy_checkpoint2(self, tmp: Path) -> Path:
        source = Path("data/synth/round4")
        snap = source / "checkpoint2_snapshot"
        if not snap.is_dir():
            self.skipTest("Local checkpoint 2 unavailable")
        shutil.copytree(snap, tmp / snap.name)
        for name in json.loads((snap / "sha256.json").read_bytes()):
            shutil.copyfile(snap / name, tmp / name)
        for name in ("r4_pilot_reconciled_sft.jsonl", "r4_pilot_roots_v1.json"):
            shutil.copyfile(source / name, tmp / name)
        verify_checkpoint2(tmp)
        return snap

    def test_batch3_catalog_and_queue_integrity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            snap = self._copy_checkpoint2(tmp)
            pilot = tmp / "r4_pilot_roots_v1.json"
            original = (snap / "r4_root_queue.jsonl").read_bytes()
            prior = list(map(json.loads, original.splitlines()))
            forbidden = {operation_key(r["operation"]) for r in prior}
            forbidden.update(operation_key(r["topic"]) for r in json.loads(pilot.read_bytes())["roots"])
            info = batch3_queue(tmp, stage=True)
            self.assertEqual(info["by_bucket"], {"algo_boundaries": 150, "ctx_decl_protocols_codable": 27,
                                                 "ctx_idioms_concurrency": 23})
            self.assertEqual(len(info["by_category"]), 12)
            self.assertEqual(info["by_model"], {"deepseek-flash": 200})
            q = tmp / BATCH3_QUEUE
            staged = q.read_bytes()
            self.assertTrue(staged.startswith(original))
            batch3_queue(tmp, stage=True)
            self.assertEqual(q.read_bytes(), staged)
            self.assertEqual((tmp / "r4_root_queue.jsonl").read_bytes(), original)
            pending = load_pending_queue_items(q, pilot_roots_path=pilot,
                                               attempted_seed_ids={r["seed_id"] for r in prior})
            self.assertEqual([i.seed_id for i in pending], [f"r4_q2_{n:06}" for n in range(1001, 1201)])
            keys = {operation_key(i.operation) for i in pending}
            self.assertEqual(len(keys), 200)
            self.assertFalse(keys & forbidden)
            for item in pending:
                prompt = build_queue_user_prompt(item)
                for field in ("initializer", "method", "argument labels", "observable property", "withLock"):
                    self.assertIn(field, prompt)
            for corrupted in (staged[:-len(staged.splitlines()[-1]) - 1],
                              staged.replace(b'001001"', b'001000"'),
                              staged.replace(b"every tested initializer", b"a hidden initializer"),
                              staged.replace(b'000001"', b'000000"')):
                q.write_bytes(corrupted)
                with self.assertRaises(ValueError):
                    batch3_queue(tmp)
            (tmp / snap.name / "r4_budget_state.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "snapshot mismatch"):
                verify_checkpoint2(tmp, resuming=True)

    def test_batch3_offline_interrupt_resume_and_exhaustion(self) -> None:
        module = "data_gen.round4_deepseek_synth"
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            snap = self._copy_checkpoint2(tmp)
            batch3_queue(tmp, stage=True)
            output = tmp / "round4_s2_batch3_report.md"
            log = tmp / "r4_call_log.jsonl"
            ledger = tmp / "r4_budget_state.json"
            first_log_count = len(log.read_bytes().splitlines())
            balance = {"is_available": True, "balance_infos": [{"currency": "USD", "total_balance": "9"}]}
            flags = ["synth", "--batch", "3", "--authorize-paid-batch3", "--out-dir", td,
                     "--report-md", str(output), "--api-workers", "1"]

            def run(*extra):
                with patch("sys.argv", [*flags, *extra]):
                    main()

            # Only the first generated response parses. Placeholders stay in the temporary directory.
            sample = ("Mock unique moonstone fixture with quartz expectations", "", "fixtureEntry",
                      "privateSolutionSentinel", "privateTestsSentinel")
            payload = _mock_payload()
            payload["choices"][0]["message"]["content"] = "mock\nresponse"
            with (
                patch(f"{module}.CompilePool"), patch(f"{module}.swift_version"),
                patch(f"{module}.is_off_peak_utc", return_value=(True, "mock")),
                patch(f"{module}.HeldOutDedup") as public, patch(f"{module}.load_prior_v3_index") as prior,
                patch(f"{module}.parse_five_sections", side_effect=[sample] + [None] * 199),
                patch(f"{module}.verify_in_docker_deterministic", return_value=(True, "ok", "")) as verify,
                patch("data_gen.deepseek_client.load_api_key", return_value="mock"),
                patch("data_gen.deepseek_client.is_off_peak_utc", return_value=(True, "mock")),
                patch.object(DeepSeekClient, "get_balance", return_value=balance) as funds,
                patch("urllib.request.urlopen", return_value=_FakeResponse(payload)) as http,
                patch("builtins.print"),
            ):
                public.return_value.check.return_value = (False, "")
                prior.return_value.check_record.return_value = (False, "")
                for invalid in (["--max-repairs", "1"], ["--disable-independent-verify"],
                                ["--report-md", str(tmp / "round4_s2_batch2_report.md")],
                                ["--queue-path", str(tmp / "r4_root_queue.jsonl")]):
                    with self.assertRaises(SystemExit):
                        run(*invalid)
                funds.assert_not_called()
                original_chat = DeepSeekClient.chat

                def interrupt_second(client, **kwargs):
                    if http.call_count == 2:
                        raise BudgetExceededError("mock stop")
                    return original_chat(client, **kwargs)

                with patch.object(DeepSeekClient, "chat", interrupt_second):
                    run()
                self.assertEqual(http.call_count, 2)
                self.assertEqual(verify.call_count, 2)
                blind = json.loads(http.call_args.args[0].data)["messages"]
                self.assertIn(sample[0], blind[1]["content"])
                self.assertNotIn(sample[3], str(blind))
                self.assertNotIn(sample[4], str(blind))
                self.assertEqual(json.loads(ledger.read_bytes())["max_budget_usd"], 2.026711036)
                # A cap below the two recorded charges must fail before another dispatch.
                with self.assertRaisesRegex(SystemExit, "cap reached"):
                    run("--checkpoint-increment-usd", "0.001")
                self.assertEqual(http.call_count, 2)
                run()
                self.assertEqual(http.call_count, 201)
                calls = list(map(json.loads, log.read_bytes().splitlines()[first_log_count:]))
                self.assertEqual([c["seed_id"] for c in calls if c["role"] == "gen"],
                                 [f"r4_q2_{n:06}" for n in range(1001, 1201)])
                self.assertEqual({c["model"] for c in calls}, {"deepseek-flash"})
                report = json.loads((tmp / "r4_batch3_report.json").read_bytes())
                self.assertEqual(report["batch_id"], 3)
                self.assertEqual(report["continuation_summary"]["attempted"], 200)
                self.assertEqual(report["family_totals"]["checkpoint_baseline_eligible"], 172)
                self.assertEqual(report["family_totals"]["net_new_eligible_by_track"],
                                 {"algo_unit": 1, "context_unit": 0})
                self.assertEqual(report["family_totals"]["combined_eligible_families"], 173)
                self.assertEqual(report["checkpoint_gate"]["new_r4_dup_drops"], 0)
                self.assertEqual(report["budget"]["effective_cap_usd"], 2.026711036)
                self.assertAlmostEqual(report["budget"]["incremental_usd_spent"],
                                       json.loads(ledger.read_bytes())["usd_spent_exact"] - 1.826711036)
                self.assertEqual(output.read_bytes(), (tmp / "r4_batch3_report.md").read_bytes())
                before = output.read_bytes()
                funds.reset_mock()
                run()
                funds.assert_not_called()
                self.assertEqual(http.call_count, 201)
                self.assertEqual(output.read_bytes(), before)
                verify_checkpoint2(tmp, resuming=True)
                self.assertEqual((tmp / "r4_batch2_report.json").read_bytes(),
                                 (snap / "r4_batch2_report.json").read_bytes())

    def test_report_preservation_guard(self) -> None:
        for protected in (
            Path("data/synth/round4/r4_pilot_report.json"),
            Path("data/synth/round4/r4_pilot_report.md"),
            Path("results/round4_s2_pilot_report.md"),
        ):
            with self.assertRaises(ValueError):
                assert_not_pilot_report_path(protected)
        assert_not_pilot_report_path(Path("results/round4_s2_continuation_report.md"))

    def test_model_subcap_flash_verify_reserve_and_call_logging(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            budget_file = tmp / "budget.json"
            log_file = tmp / "calls.jsonl"
            msgs = [{"role": "user", "content": "implement swift protocol"}]
            pro_wc = estimate_worst_case_request_cost_usd("deepseek-v4-pro", msgs, 2000, is_off_peak=True)

            client = DeepSeekClient(
                max_budget_usd=5.00,
                off_peak_only=False,
                budget_state_path=budget_file,
                api_key="test-key",
                model_budget_caps={"deepseek-v4-pro": pro_wc * 1.2},
                call_log_path=log_file,
            )

            entered = threading.Event()
            release = threading.Event()

            def slow_pro(*args, **kwargs):
                entered.set()
                release.wait(timeout=5)
                return _FakeResponse(_mock_payload(400, 300, 1200))  # within the ~408-token request bound

            pro_done: list[str] = []

            def worker_pro() -> None:
                c, _ = client.chat(
                    model="deepseek-v4-pro",
                    messages=msgs,
                    max_tokens=2000,
                    role="gen",
                    seed_id="r4_q2_000001",
                    root_id="root_aaa",
                )
                pro_done.append(c)

            with patch("urllib.request.urlopen", side_effect=slow_pro), \
                 patch("data_gen.deepseek_client.is_off_peak_utc", return_value=(True, "mock off-peak")):
                t = threading.Thread(target=worker_pro)
                t.start()
                self.assertTrue(entered.wait(timeout=2))

                # Concurrent second Pro call must be rejected by Pro sub-cap
                with self.assertRaises(ModelBudgetExceededError):
                    client.chat(model="deepseek-v4-pro", messages=msgs, max_tokens=2000, role="gen")

                release.set()
                t.join(timeout=5)
            self.assertEqual(pro_done, ["ok"])  # a worker-thread failure must fail the test, not pass silently

            # Meanwhile Flash still succeeds under the $5 global cap
            with patch("urllib.request.urlopen", return_value=_FakeResponse(_mock_payload(400, 300, 800))), \
                 patch("data_gen.deepseek_client.is_off_peak_utc", return_value=(True, "mock off-peak")):
                client.chat(
                    model="deepseek-flash",
                    messages=msgs,
                    max_tokens=1600,
                    role="indep_verify",
                    seed_id="r4_q2_000001",
                    root_id="root_aaa",
                )

            # Verify call log captured model, role, seed_id, root_id, and cost
            with log_file.open(encoding="utf-8") as fl:
                log_rows = [json.loads(l) for l in fl if l.strip()]
            self.assertEqual(len(log_rows), 2)
            self.assertEqual({r["role"] for r in log_rows}, {"gen", "indep_verify"})
            self.assertEqual({r["model"] for r in log_rows}, {"deepseek-v4-pro", "deepseek-flash"})

            # Verify Flash reserve floor check blocks non-verify repair when remaining budget <= $0.50
            tight_client = DeepSeekClient(
                max_budget_usd=1.45,
                initial_usd_spent=0.995,
                off_peak_only=False,
                api_key="test-key",
            )
            self.assertFalse(
                tight_client.can_afford_with_reserve("deepseek-flash", msgs, 2000, reserve_floor_usd=0.50)
            )
            self.assertTrue(
                tight_client.can_afford_with_reserve("deepseek-flash", msgs, 2000, reserve_floor_usd=0.10)
            )

    def test_checkpoint_gate_and_rebalancer(self) -> None:
        words = [
            "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel",
            "india", "juliet", "kilo", "lima", "mike", "november", "oscar", "papa",
            "quebec", "romeo", "sierra", "tango", "uniform", "victor", "whiskey", "xray",
        ]

        def _mk_sft(idx: int, track: str, indep: bool) -> dict:
            w = words[(idx - 1) % len(words)]
            fp = compute_root_fingerprint(
                track=track,
                category="Generics & Where Constraints" if track == "context_unit" else "Boundary & Edge-Case Arrays/Strings",
                operation=f"{w}_op_{track}_{idx}",
                input_structure=f"{w}_struct_{idx}",
                behavioral_contract=f"{w}_contract_{idx}",
            )
            return {
                "id": f"r4_q2_{idx:06d}",
                "root_id": f"root_{fp[:16]}",
                "family_id": f"fam_{fp[:16]}",
                "root_fingerprint": fp,
                "bucket": "ctx_decl_protocols_codable" if track == "context_unit" else "algo_boundaries",
                "track": track,
                "category": "Generics & Where Constraints" if track == "context_unit" else "Boundary & Edge-Case Arrays/Strings",
                "difficulty": "medium",
                "teacher": "deepseek-flash",
                "independently_verified": indep,
                "repaired": False,
                "train_only": not indep,
                "user": f"Build {w}Module{idx} handling {w}Payload{idx} with {w}Rule{idx} and {w}Limit{idx}.",
                "context": f"struct {w.title()}Box{idx} {{ let {w}Field{idx}: Int }}" if track == "context_unit" else "",
                "assistant": f"```swift\nfunc {w}Transform{idx}(_ {w}Input{idx}: Int) -> Int {{ let {w}Out{idx} = {w}Input{idx} * {idx + 3}; return {w}Out{idx} }}\n```",
                "tests": f"assert({w}Transform{idx}({idx}) == {idx * (idx + 3)})",
            }

        new_sft = [_mk_sft(i, "algo_unit" if i % 2 == 0 else "context_unit", True) for i in range(1, 25)]
        new_state = [
            {
                "seed_id": r["id"],
                "root_id": r["root_id"],
                "family_id": r["family_id"],
                "bucket": r["bucket"],
                "track": r["track"],
                "category": r["category"],
                "difficulty": r["difficulty"],
                "model": "deepseek-flash",
                "status": "pass",
                "repaired": False,
                "repair_attempted": False,
                "independently_verified": True,
                "cost_usd": 0.02,
            }
            for r in new_sft
        ]
        rep = evaluate_checkpoint_and_build_continuation_report(
            pilot_reconciled_sft=[],
            new_state=new_state,
            new_sft=new_sft,
            new_rl=new_sft,
            new_repairs=[],
            stop_reason="checkpoint_reached",
            elapsed_min=5.0,
            incremental_usd_spent=0.48,
            cumulative_usd_spent=1.475,
            max_budget_usd=5.00,
        )
        self.assertTrue(rep["checkpoint_gate"]["passed"])
        self.assertEqual(rep["checkpoint_gate"]["net_new_eligible_families"], 24)
        self.assertEqual(rep["checkpoint_gate"]["new_r4_dup_rate"], 0.0)
        md = render_continuation_report_md(rep)
        self.assertIn("Round 4 §2 DeepSeek Continuation Report", md)
        self.assertIn("PASS", md)

        # Even a large gain in a single track cannot satisfy the Batch 3 target.
        for rows, ready in [(new_sft[:2], True), (new_sft[::2], False)]:
            gate = evaluate_checkpoint_and_build_continuation_report(
                batch_id=3, target_per_track=1, pilot_reconciled_sft=[], new_state=[],
                new_sft=rows, new_rl=rows, new_repairs=[], stop_reason="test",
                elapsed_min=1, incremental_usd_spent=0.01, cumulative_usd_spent=1.84,
            )["checkpoint_gate"]
            self.assertEqual(gate["passed"], ready)
            self.assertEqual(gate["action"], "stop_for_review")

        # A newly ineligible prior family is a loss, even though no new ID was added.
        sibling = dict(new_sft[0], id="different_seed", train_only=True, independently_verified=False)
        lost = evaluate_checkpoint_and_build_continuation_report(
            pilot_reconciled_sft=new_sft, new_state=[dict(new_state[0], independently_verified=False)],
            new_sft=[sibling], new_rl=[sibling], new_repairs=[], stop_reason="test",
            elapsed_min=1, incremental_usd_spent=0.01, cumulative_usd_spent=1.49,
        )
        self.assertEqual(lost["checkpoint_gate"]["net_new_eligible_families"], -1)
        self.assertEqual(lost["by_track"]["context_unit"]["net_new_eligible_families"], -1)

        # Rebalancer shifts weight toward algo when algo has larger deficit, and to context once holdouts are met
        w_short_algo = compute_rebalanced_bucket_weights(
            context_eligible_families=90, algo_eligible_families=20, target_per_track=100
        )
        self.assertGreater(w_short_algo["algo_boundaries"], 0.50)
        w_done = compute_rebalanced_bucket_weights(
            context_eligible_families=100, algo_eligible_families=100, target_per_track=100
        )
        self.assertEqual(w_done["algo_boundaries"], 0.25)
        self.assertAlmostEqual(
            w_done["ctx_decl_protocols_codable"] + w_done["ctx_idioms_concurrency"], 0.75, places=4
        )


if __name__ == "__main__":
    unittest.main()
