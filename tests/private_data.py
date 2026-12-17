"""Test helpers for git-ignored private data.

Unit tests should run anywhere, so they use small fixture files instead of private corpora.
Checks that verify the real private corpora, runs or snapshots are integration checks: they
run where that data exists and skip with an explicit reason in a public clone. Production code
keeps its fail-closed checks either way.
"""
from __future__ import annotations

import atexit
import functools
import json
import shutil
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _present(path: Path) -> bool:
    p = path if path.is_absolute() else REPO / path
    return p.is_file() or (p.is_dir() and any(p.iterdir()))


def _shown(path: Path) -> str:
    try:
        return str(path.relative_to(REPO))
    except ValueError:
        return str(path)


def missing_private(*paths: str | Path) -> list[str]:
    """The given paths that are absent, shown repo-relative (a directory counts only if nonempty)."""
    return [_shown(Path(p)) for p in paths if not _present(Path(p))]


def requires_private(*paths: str | Path):
    """Skip a test or class unless every listed private path is present."""
    gone = missing_private(*paths)
    return unittest.skipIf(bool(gone), "private integration check; git-ignored data absent: " + ", ".join(gone))


@functools.lru_cache(maxsize=None)
def fixture_prior_v3_files() -> dict[str, Path]:
    """Stand-ins for the private Round 3 DeepSeek corpora, one unrelated row each.

    Same names as `round4_split.DEFAULT_PRIOR_V3_FILES`, so screening code runs unchanged.
    """
    root = Path(tempfile.mkdtemp(prefix="r4_prior_v3_fixture_"))
    atexit.register(shutil.rmtree, root, True)
    files = {}
    for name, body in (
        ("v3_deepseek_sft", "Fixture only: convert a lighthouse keeper's tide log into hourly buckets."),
        ("v3_deepseek_rl", "Fixture only: rank orchard ladders by rung wear and paint colour."),
    ):
        row = {"id": f"{name}_fixture_0", "user": body,
               "assistant": f"func {name.replace('_', '')}Fixture() -> Int {{ return 7 }}"}
        path = root / f"{name}.jsonl"
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        files[name] = path
    return files
