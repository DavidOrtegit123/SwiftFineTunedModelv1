"""Fetch nuprl/MultiPL-E humaneval-swift (default) or mbpp-swift into data/eval/ (stdlib only)."""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "data/eval"
API_BASE = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=nuprl/MultiPL-E&split=test"
)


def fetch_all(config: str) -> list[dict]:
    rows: list[dict] = []
    offset = 0
    page_size = 100
    while True:
        url = f"{API_BASE}&config={config}&offset={offset}&length={page_size}"
        with urllib.request.urlopen(url, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        batch = payload.get("rows", [])
        if not batch:
            break
        for item in batch:
            row = item["row"]
            rows.append({
                "id": int(item["row_idx"]),
                "name": row["name"],
                "prompt": row["prompt"],
                "tests": row["tests"],
                "stop_tokens": row.get("stop_tokens", ["\n}"]),
            })
        offset += len(batch)
        if offset >= int(payload.get("num_rows_total", 0)):
            break
    return rows


def main() -> None:
    config = sys.argv[1] if len(sys.argv) > 1 else "humaneval-swift"
    if config not in ("humaneval-swift", "mbpp-swift"):
        raise SystemExit(f"unknown config {config}")
    out = OUT / f"{config.replace('-', '_')}.jsonl"
    rows = fetch_all(config)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} problems to {out}")


if __name__ == "__main__":
    main()
