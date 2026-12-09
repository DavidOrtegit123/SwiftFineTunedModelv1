"""Fetch nuprl/MultiPL-E humaneval-swift into data/eval/humaneval_swift.jsonl (stdlib only)."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "data/eval/humaneval_swift.jsonl"
API_BASE = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=nuprl/MultiPL-E&config=humaneval-swift&split=test"
)


def fetch_all() -> list[dict]:
    rows: list[dict] = []
    offset = 0
    page_size = 100
    while True:
        url = f"{API_BASE}&offset={offset}&length={page_size}"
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
    rows = fetch_all()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} problems to {OUT}")


if __name__ == "__main__":
    main()
