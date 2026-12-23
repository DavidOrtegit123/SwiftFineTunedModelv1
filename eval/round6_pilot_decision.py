"""Apply the Round 6 pilot's decision rule (configs/round6_step2_pilot.json). It approves nothing: "go" means ask the
owner for the build."""
from __future__ import annotations

import json
from pathlib import Path

from eval.round6_pooled_compare import stratified_bootstrap

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs/round6_step2_pilot.json"
MIN_PAIRS, MIN_YIELD, MIN_SUPPORT, MAX_WRONG = 150, 0.5, 0.8, 0.1
BUILD_USD, FILES, SUPPLY_MARGIN = 6.50, 50, 3


def decide(pairs: list[tuple[bool, bool]], *, usd_per_answer: dict[str, float], unique_filtered_rows: int,
           b_supported: tuple[int, int], wrong_share: float, pilot_usd: float, rows_needed: int | None = None) -> dict:
    """`pairs`: (A usable, B usable) for each task that both arms answered. `b_supported`: (tasks where the description
    determines the tested value, tasks read) among those B passed and A got wrong."""
    if rows_needed is None:
        rows_needed = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))["target"]["new_rows_needed"]
    if len(pairs) < MIN_PAIRS:
        return {"verdict": "incomplete", "pairs": len(pairs)}
    gain = stratified_bootstrap([[int(b) - int(a) for a, b in pairs]], 20000)
    yes, read = b_supported
    arm = "B" if gain["ci95_pp"][0] > 0 and yes >= MIN_SUPPORT * read else "A"
    usable = sum(p["AB".index(arm)] for p in pairs)
    rate = usable / len(pairs)
    build_usd = rows_needed * usd_per_answer[arm] / rate if usable else float("inf")
    supply = unique_filtered_rows * FILES * rate
    if build_usd > BUILD_USD - pilot_usd:
        verdict = "stop_cost"
    elif supply < SUPPLY_MARGIN * rows_needed:
        verdict = "measure_second_file"
    elif rate < MIN_YIELD or wrong_share > MAX_WRONG:
        verdict = "ask_owner"
    else:
        verdict = "go"
    return {"verdict": verdict, "arm": arm, "pairs": len(pairs), "usable": usable, "yield": round(rate, 4),
            "b_minus_a": gain, "rows_needed": rows_needed, "build_usd": round(build_usd, 2),
            "projected_supply": int(supply), "wrong_share": wrong_share}
