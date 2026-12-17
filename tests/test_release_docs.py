"""Guards the local release-doc corrections (README and both model cards)."""
import re
import unittest
from pathlib import Path

from tests.private_data import requires_private

ROOT = Path(__file__).resolve().parents[1]
DOCS = {
    "README": ROOT / "README.md",
    "card0.5": ROOT / "release/MODEL_CARD.md",
    "card1.5": ROOT / "release/MODEL_CARD_1.5B.md",
}
APPENDIX = (ROOT / "release/BENCHMARK_OVERLAP_APPENDIX.md").read_text().rstrip("\n")
REPORT_PATH = ROOT / "results/round4_s2_v3_he_contamination.md"  # private audit report, git-ignored
FORBIDDEN = [
    "HeldOutDedup", "WINNER", "strictly outperforms", "every single metric",
    "strictly beats", "sweet spot", "Reproducible", "Best quality", "Evaluated strictly zero-shot",
    "Held-Out Eval Only", "lifts `Qwen2.5-Coder-1.5B-Instruct`", "strictly deduplicated",
]


def ids(text: str, row_label: str) -> list[int]:
    for line in text.splitlines():
        if line.lower().startswith("| training | " + row_label.lower()):
            return [int(x) for x in re.findall(r"\d+", line.split("|")[4])]
    raise AssertionError(row_label)


LABELS = ("Strict |", "Strict, uncertain only", "Broad", "Functional only")


class ReleaseDocs(unittest.TestCase):
    def test_no_retracted_claims(self):
        for name, path in DOCS.items() | {"RESULTS": ROOT / "RESULTS.md"}.items():
            text = path.read_text()
            for phrase in FORBIDDEN:
                self.assertNotIn(phrase, text, f"{name}: {phrase}")

    def test_disclosure_and_appendix_present(self):
        for name, path in DOCS.items():
            text = path.read_text()
            self.assertIn("> **Benchmark overlap.**", text, name)
            self.assertIn("direct matches to 38 of 158", text, name)
            self.assertIn("raises the total to 84", text, name)
            self.assertTrue(text.rstrip("\n").endswith(APPENDIX), f"{name}: appendix not embedded verbatim")
            self.assertLess(text.index("> **Benchmark overlap.**"), text.index("| Model / Stage"), name)

    def test_checkpoint_sentences(self):
        self.assertIn("66 of 158 tasks (41.8%)", DOCS["card0.5"].read_text())
        self.assertIn("66 of 158 tasks (41.8%)", DOCS["README"].read_text())
        c = DOCS["card1.5"].read_text()
        for s in ("87 of 158 tasks (55.1%)", "63 of 120 (52.5%)", "44 of 74 (59.5%)"):
            self.assertIn(s, c)

    def test_appendix_lists_are_consistent(self):
        strict, unc, broad, func = (ids(APPENDIX, label) for label in LABELS)
        self.assertEqual((len(strict), len(unc), len(broad), len(func)), (38, 6, 84, 7))
        self.assertEqual(len(set(strict) - set(unc)), 32)
        self.assertTrue(set(strict) <= set(broad) and set(unc) <= set(strict))
        self.assertFalse(set(func) & set(broad))
        self.assertIn("| Validation | Strict | 2 | 64, 118 |", APPENDIX)
        self.assertIn("| Validation | Broad (includes strict) | 8 | 30, 47, 64, 110, 118, 135, 140, 158 |", APPENDIX)

    @requires_private(REPORT_PATH)
    def test_appendix_lists_match_private_audit_report(self):
        report = REPORT_PATH.read_text()
        for label in LABELS:
            self.assertEqual(ids(APPENDIX, label), ids(report, label), label)

    def test_public_safe(self):
        for name, path in DOCS.items():
            text = path.read_text()
            for bad in ("/Users/", "results/", "data/synth", "3B", "sha256"):
                self.assertNotIn(bad, text.split("## Appendix")[-1] if bad != "/Users/" else text, f"{name}: {bad}")


if __name__ == "__main__":
    unittest.main()
