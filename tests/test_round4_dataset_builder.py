"""Offline tests for the Round 4 A100 dataset builder (no network, no Docker).

Fake screens stand in for held-out dedup and detector v2 (their real behaviour has its own suites). The SFT prefix
tests use the trainer's own `tokenize_sft_examples` and are skipped without torch; the real-tokenizer test also
needs transformers and the local release tokenizer. Run everything with:
    uv run --offline --with torch --with transformers python -m unittest tests.test_round4_dataset_builder
"""
from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from data_gen import round4_dataset_builder as B

try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

CP15 = B.ROOT / "data/synth/round4/checkpoint15_exercism_full"


def sft_row(i: str, fam: str, *, train_only: bool, holdout: bool | None = None, source: str = "src_a", **kw) -> dict:
    r = {"id": i, "family_id": fam, "source": source, "system": "You are an expert Swift programmer.",
         "user": f"Write func f{i}.", "assistant": f"```swift\nfunc f{i}() -> Int {{ 1 }}\n```", "context": "",
         "tests": "assert(true)", "track": "algo_unit", "train_only": train_only}
    if holdout is not None:
        r["holdout_eligible"] = holdout
    return r | kw


def rl_row(i: str, fam: str, *, train_only: bool, holdout: bool | None = None, source: str = "src_a", **kw) -> dict:
    r = sft_row(i, fam, train_only=train_only, holdout=holdout, source=source)
    del r["assistant"]
    return r | {"kind": "unit_assert", "pass_marker": "per_job_secret_v2"} | kw


def ok_screen(sft, rl):
    return [], {"fake": True}


def fake_prefix(rows):
    return [], {r["id"]: {"total_tokens": 10, "supervised_tokens": 4} for r in rows}


def ok_launcher():
    return {"ok": True, "missing": {}, "entrypoints_not_bundled": []}


def screens(**kw) -> B.Screens:
    return B.Screens(**({"dedup": ok_screen, "detector": ok_screen, "sft_prefix": fake_prefix,
                         "launcher": ok_launcher, "tokenizer_info": {"fake": True}} | kw))


class BuilderCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def write(self, name: str, rows: list[dict]) -> Path:
        p = self.tmp / name
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return p

    def inputs(self, sft: list[dict], rl: list[dict], holdout: list[str] | None = None):
        hp = None
        if holdout is not None:
            hp = self.tmp / "holdout.json"
            hp.write_text(json.dumps(holdout))
        return [self.write("sft.jsonl", sft)], [self.write("rl.jsonl", rl)], hp

    def refused(self, sft, rl, holdout=None, **kw) -> list[str]:
        s, r, h = self.inputs(sft, rl, holdout)
        out = self.tmp / "out"
        with self.assertRaises(B.BuildError) as cm:
            B.build(s, r, out, holdout_path=h, screens=kw.pop("scr", screens()), **kw)
        self.assertFalse(out.exists(), "a refused build must write nothing")
        return cm.exception.violations


class VerdictReuseTests(BuilderCase):
    def setUp(self):
        super().setUp()
        from data_gen import round4_detector_v2 as D, round4_overlap_screen as scr
        from data_gen.round4_v3_exposure_audit import normalize_export_row

        self.s = sft_row("a", "fam", train_only=True)
        self.r = rl_row("a", "fam", train_only=True)
        self.hit = {"task": "task", "signals": {"S_sig": True}}
        self.result = {"restriction": "needs_review", "hits": [self.hit], "reasons": [{"layer": "detector"}]}
        self.reviews = [{"id": "a", "task": "task", "family": "fam", "verdict": "false_positive", "uncertain": False}]
        self.status = {"after_review": "kept"}
        rows = []
        for kind, split, row in [("sft", "sft_train", self.s), ("rl", "rl_problems", self.r)]:
            ck = normalize_export_row(row, split=split, row_index=0)["content_key"]
            rows.append({"id": "a", "family": "fam", "split": kind, "content_key": ck, "hits": [self.hit]})
        self.basis = {"families": {"fam": self.status}, "rows": rows}
        originals = {("a", "sft"): self.s.copy(), ("a", "rl"): self.r.copy()}
        for module, attr, value in [
            (B, "_review_inputs", (self.basis, self.reviews, originals)),
            (D, "verify_pins", {}), (D, "load_frozen_prep", ({}, {"spec_sha256": "spec"})),
            (scr, "load_adjudication", []), (scr, "load_reviews", []), (scr, "build_denylist", {}),
            (scr, "classify_record", self.result),
        ]:
            self.enterContext(patch.object(module, attr, return_value=value))

    def test_default_refuses_and_opt_in_reports_raw_hits(self):
        self.refused([self.s], [self.r], scr=screens(detector=B.detector_v2_violations))
        s, r, _ = self.inputs([self.s], [self.r])
        m = B.build(s, r, self.tmp / "out", screens=screens(), reuse_checkpoint10_verdicts=True, dry_run=True)
        self.assertFalse(m["invariants"]["detector_v2_none"])
        self.assertTrue(m["invariants"]["detector_v2_no_unresolved"])
        self.assertEqual(m["detector_v2"]["verdict_resolution"]["resolved"], [["a", "task"]])

    def test_changed_metadata_or_missing_view(self):
        for r in ([], [self.r | {"train_only": False}], [self.r | {"family_id": "other"}],
                  [self.r | {"tests": "changed"}]):
            self.refused([self.s], r, reuse_checkpoint10_verdicts=True)

    def test_prior_blocks_apply_even_without_hits(self):
        self.result.update(restriction="none", hits=[], reasons=[])
        for status in ("quarantined", "excluded", "blocked_v3_exposure"):
            self.status["after_review"] = status
            self.refused([self.s], [self.r], reuse_checkpoint10_verdicts=True)

    def test_no_override_of_other_layers_or_dedup(self):
        self.result["reasons"].append({"layer": "denylist_key"})
        self.refused([self.s], [self.r], reuse_checkpoint10_verdicts=True)
        self.result["reasons"].pop()
        self.refused([self.s], [self.r], reuse_checkpoint10_verdicts=True,
                     scr=screens(dedup=lambda *_: (["dedup"], {})))

    def test_missing_duplicate_uncertain_and_mismatched_verdict(self):
        v = self.reviews[0]
        for reviews in ([], [v, v], [v | {"uncertain": True}], [v | {"family": "other"}]):
            self.reviews[:] = reviews
            self.refused([self.s], [self.r], reuse_checkpoint10_verdicts=True)

    def test_unreviewed_new_task_or_external_hit(self):
        self.result["hits"] = [self.hit, self.hit | {"task": "new"}]
        self.refused([self.s], [self.r], reuse_checkpoint10_verdicts=True)
        self.result["hits"] = [self.hit]
        self.refused([self.s | {"id": "b", "family_id": "ext"}],
                     [self.r | {"id": "b", "family_id": "ext"}], reuse_checkpoint10_verdicts=True)


class SplitInvariantTests(BuilderCase):
    def base(self):
        sft = [sft_row("a1", "fA", train_only=False), sft_row("a2", "fA", train_only=False),
               sft_row("b1", "fB", train_only=True, holdout=False, source="exercism_swift"),
               sft_row("c1", "fC", train_only=False)]
        rl = [rl_row("a1", "fA", train_only=False), rl_row("b1", "fB", train_only=True, holdout=False,
                                                           source="exercism_swift"),
              rl_row("c1", "fC", train_only=False)]
        return sft, rl

    def test_train_only_family_in_holdout_is_refused(self):
        sft, rl = self.base()
        v = self.refused(sft, rl, ["fB"])
        self.assertTrue(any("train_only/holdout-ineligible row in holdout family fB" in x for x in v), v)

    def test_holdout_eligible_false_without_train_only_is_refused(self):
        sft, rl = self.base()
        sft[0]["holdout_eligible"] = False
        v = self.refused(sft, rl, ["fA"])
        self.assertTrue(any("sft a1" in x for x in v), v)

    def test_unknown_holdout_family_is_refused(self):
        sft, rl = self.base()
        self.assertTrue(any("fZ has no SFT row" in x for x in self.refused(sft, rl, ["fZ"])))

    def test_whole_family_split_and_rl_held_back(self):
        sft, rl = self.base()
        s, r, h = self.inputs(sft, rl, ["fA"])
        out = self.tmp / "out"
        man = B.build(s, r, out, holdout_path=h, screens=screens())
        val = [json.loads(x) for x in (out / "sft_val.jsonl").read_text().splitlines()]
        train = [json.loads(x) for x in (out / "sft_train.jsonl").read_text().splitlines()]
        rlp = [json.loads(x) for x in (out / "rl_problems.jsonl").read_text().splitlines()]
        self.assertEqual({x["id"] for x in val}, {"a1", "a2"})
        self.assertEqual({x["family_id"] for x in train} & {x["family_id"] for x in val}, set())
        self.assertEqual({x["family_id"] for x in rlp}, {"fB", "fC"})
        self.assertTrue(all(x["train_only"] is False for x in val))
        self.assertEqual(man["totals"]["rl_held_back"], {"rows": 1, "families": 1})
        self.assertEqual(man["per_source"]["exercism_swift"]["sft_val"]["rows"], 0)
        self.assertEqual(man["per_source"]["exercism_swift"]["train_only_rows"], 2)
        self.assertEqual(man["outputs"]["sft_val.jsonl"]["rows"], 2)

    def test_assign_splits_reports_cross_family_leak(self):
        # a row whose family is held out but which appears (by id) only on the train side cannot exist; check the
        # explicit separation guard by feeding an RL row of a held-out family flagged train_only.
        sft, rl = self.base()
        rl[0]["train_only"] = True
        _, v = B.assign_splits(sft, rl, ["fA"])
        self.assertTrue(any("rl a1" in x for x in v), v)

    def test_schema_violations(self):
        sft, rl = self.base()
        sft.append(dict(sft[0]))  # duplicate id
        rl[0]["kind"] = "free_text"
        del sft[1]["train_only"]
        rl[1]["pass_marker"] = "__SWIFTBENCH_PASS__"
        v = self.refused(sft, rl)
        joined = "\n".join(v)
        for needle in ("duplicate id 'a1'", "kind 'free_text'", "'train_only' must be a bool",
                       "unexpected pass_marker"):
            self.assertIn(needle, joined)

    def test_out_dir_inside_frozen_locations_is_refused(self):
        sft, rl = self.base()
        s, r, _ = self.inputs(sft, rl)
        for bad in ("data/eval/x", "configs", "checkpoints/release/new"):
            with self.assertRaises(B.BuildError):
                B.build(s, r, B.ROOT / bad, screens=screens())
        self.assertFalse((B.ROOT / "data/eval/x").exists())


class ScreenFailClosedTests(BuilderCase):
    def rows(self):
        return [sft_row("a1", "fA", train_only=False)], [rl_row("a1", "fA", train_only=False)]

    def test_detector_restriction_is_refused(self):
        def det(sft, rl):
            return ["rl a1: detector v2 restriction needs_review ['SwiftEval_7']"], {}
        v = self.refused(*self.rows(), scr=screens(detector=det))
        self.assertIn("needs_review", v[0])

    def test_detector_pin_drift_stops_the_build(self):
        def det(sft, rl):
            raise SystemExit("checkpoint 12 pin mismatch: x, stop")
        s, r, _ = self.inputs(*self.rows())
        with self.assertRaises(SystemExit) as cm:
            B.build(s, r, self.tmp / "out", screens=screens(detector=det))
        self.assertIn("pin mismatch", str(cm.exception))
        self.assertFalse((self.tmp / "out").exists())

    def test_heldout_dedup_hit_is_refused(self):
        def dd(sft, rl):
            return ["sft a1: held-out dedup containment:humaneval:HumanEval_53_add:0.85"], {}
        self.assertIn("HumanEval_53", self.refused(*self.rows(), scr=screens(dedup=dd))[0])

    def test_real_dedup_screen_runs_on_both_kinds(self):
        class Fake:
            source_hashes, source_counts = {"x": "y"}, {"x": 1}

            def __init__(self):
                self.seen = []

            def check(self, prompt, response="", *, context="", tests="", entrypoint=""):
                self.seen.append((prompt, response))
                return response == "" and "a1" in prompt, "fake_rl_hit"
        f = Fake()
        v, info = B.heldout_dedup_violations(*self.rows(), dedup=f)
        self.assertEqual(len(f.seen), 2)
        self.assertEqual(v, ["rl a1: held-out dedup fake_rl_hit"])
        self.assertEqual(info["eval_source_counts"], {"x": 1})

    def test_launcher_gap_is_refused(self):
        def bad():
            return {"ok": False, "missing": {"scripts/colab_r4_smoke_profile.py": ["data_gen/dedup.py"]},
                    "entrypoints_not_bundled": []}
        self.assertIn("data_gen/dedup.py", self.refused(*self.rows(), scr=screens(launcher=bad))[0])

    def test_rl_marker_readiness(self):
        sft, rl = self.rows()
        rl[0]["tests"] = 'print("__SWIFT_UNIT_PASS__")\nexit(0)'
        v = B.rl_marker_violations(rl)
        self.assertTrue(any("tests mentions a pass-marker prefix" in x for x in v), v)
        self.assertEqual(B.rl_marker_violations(self.rows()[1]), [])
        self.assertTrue(any("pass-marker" in x for x in self.refused(sft, rl)))


class ManifestAndReplayTests(BuilderCase):
    def rows(self):
        sft = [sft_row("a1", "fA", train_only=False), sft_row("e1", "fE", train_only=True, holdout=False,
                                                              source="exercism_swift", context_quality="algo_unit")]
        rl = [rl_row("a1", "fA", train_only=False), rl_row("e1", "fE", train_only=True, holdout=False,
                                                           source="exercism_swift")]
        return sft, rl

    def test_dry_run_writes_only_the_manifest(self):
        s, r, _ = self.inputs(*self.rows())
        out = self.tmp / "dry"
        man = B.build(s, r, out, dry_run=True, screens=screens())
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["dataset_manifest.json"])
        self.assertTrue(man["dry_run"])
        self.assertFalse(man["sealed_split_or_lock_modified"])
        self.assertEqual(set(man["outputs"]), set(B.OUTPUT_FILES))
        self.assertEqual(man["context_quality_mix"]["sft_train"], {"<absent>": 1, "algo_unit": 1})

    def test_byte_identical_replay_and_manifest_hashes(self):
        s, r, _ = self.inputs(*self.rows())
        o1, o2, o3 = self.tmp / "o1", self.tmp / "o2", self.tmp / "o3"
        m1 = B.build(s, r, o1, screens=screens())
        B.build(s, r, o2, screens=screens())
        m3 = B.build(s, r, o3, dry_run=True, screens=screens())
        for name in (*B.OUTPUT_FILES, B.MANIFEST_NAME):
            self.assertEqual((o1 / name).read_bytes(), (o2 / name).read_bytes(), name)
        for name in B.OUTPUT_FILES:
            self.assertEqual(m1["outputs"][name]["sha256"], B.sha256_bytes((o1 / name).read_bytes()))
            self.assertEqual(m3["outputs"][name]["sha256"], m1["outputs"][name]["sha256"])  # dry run predicts bytes


class LauncherCheckTests(unittest.TestCase):
    def test_real_bundle_covers_every_entrypoint(self):
        rep = B.launcher_import_check()
        self.assertTrue(rep["ok"], rep)
        for need in ("data_gen/__init__.py", "data_gen/dedup.py", "scripts/train_state.py", "scripts/bf16_optim.py",
                     "eval/score.py", "eval/sandbox.py"):
            self.assertIn(need, rep["modules_checked"])

    def test_missing_member_is_reported(self):
        from scripts.make_phase_launcher import bundle_members
        members = [m for m in bundle_members() if m != "data_gen/dedup.py"]
        rep = B.launcher_import_check(members=members)
        self.assertFalse(rep["ok"])
        self.assertTrue(any("data_gen/dedup.py" in v for v in rep["missing"].values()), rep["missing"])

    def test_slim_bundle_without_data_gen_init_fails(self):
        from scripts.make_phase_launcher import bundle_members
        members = [m for m in bundle_members() if not m.startswith("data_gen/")]
        rep = B.launcher_import_check(members=members)
        self.assertFalse(rep["ok"])
        self.assertTrue(any("data_gen/__init__.py" in v for v in rep["missing"].values()))


class FakeTok:
    """Character tokenizer with a toggleable prompt-boundary rewrite."""

    def __init__(self, shift: bool = False):
        self.shift = shift

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False):
        s = "".join(f"<{m['role']}>{m['content']}" for m in msgs)
        if add_generation_prompt:
            s += "<assistant>" + ("X" if self.shift else "")
        return s

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


@unittest.skipUnless(HAVE_TORCH, "the trainer module imports torch")
class SftPrefixTests(unittest.TestCase):
    def test_exact_prefix_passes_and_counts_tokens(self):
        rows = [sft_row("a1", "fA", train_only=False)]
        v, per = B.sft_prefix_violations(rows, FakeTok(), max_seq_len=2048)
        self.assertEqual(v, [])
        self.assertEqual(per["a1"]["supervised_tokens"], len("<assistant>" + rows[0]["assistant"])
                         - len("<assistant>"))

    def test_shifted_boundary_is_a_violation(self):
        v, _ = B.sft_prefix_violations([sft_row("a1", "fA", train_only=False)], FakeTok(shift=True))
        self.assertIn("prefix mismatch", v[0])

    def test_row_the_trainer_would_skip_is_a_violation(self):
        v, _ = B.sft_prefix_violations([sft_row("a1", "fA", train_only=False)], FakeTok(), max_seq_len=20)
        self.assertIn("skipped by the trainer", v[0])

    @unittest.skipUnless((B.TOKENIZER_DIR / "tokenizer.json").is_file() and
                         (CP15 / "exercism_train_only_sft.jsonl").is_file(), "local tokenizer or checkpoint 15 absent")
    def test_real_tokenizer_on_checkpoint15_rows(self):
        try:
            tok = B.load_tokenizer()
        except ImportError:
            self.skipTest("transformers not installed")
        rows = B.read_jsonl(CP15 / "exercism_train_only_sft.jsonl")
        v, per = B.sft_prefix_violations(rows, tok)
        self.assertEqual(v, [])
        self.assertEqual(len(per), len(rows))


if __name__ == "__main__":
    unittest.main()
