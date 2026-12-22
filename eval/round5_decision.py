"""Round 5 pass mark, fixed before training (configs/round5_recipe.json). It never promotes or publishes a model.

    uv run --offline --no-sync python -m eval.round5_decision DEV_COMPARE.json TRANSFER_COMPARE.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

CANDIDATE, DEV_REFERENCE, PUBLIC_REFERENCE = "r5-grpo", "control", "stock"
FORM_LOSS_LIMIT_PP = 10.0


class DecisionError(ValueError):
    pass


def decide(dev: dict, public: dict) -> dict:
    """`dev`: `round4_tier_eval dev-compare` output. `public`: `round4_public_transfer compare` output."""
    for name, rep, ref in (("dev_cal", dev, DEV_REFERENCE), ("public", public, PUBLIC_REFERENCE)):
        if (rep.get("candidate"), rep.get("reference")) != (CANDIDATE, ref):
            raise DecisionError(f"{name}: expected {CANDIDATE} versus {ref}, "
                                f"got {rep.get('candidate')} versus {rep.get('reference')}")
    private_ok = (dev["overall_pass_at_1_bootstrap"]["ci95_pp"][0] > 0
                  and min(dev["by_form_delta_pp"].values()) >= -FORM_LOSS_LIMIT_PP)
    public_ok = public["humaneval_swift"]["bootstrap"]["ci95_pp"][0] > 0
    verdict = "stop_0.5b" if not private_ok else "move_to_1.5b" if public_ok else "private_gain_only"
    return {"verdict": verdict, "private_mark": private_ok, "public_mark": public_ok, "is_promotion_decision": False}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    print(json.dumps(decide(*(json.loads(Path(p).read_text(encoding="utf-8")) for p in sys.argv[1:])), indent=1))
