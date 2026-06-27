from __future__ import annotations

import argparse
import sys
import types
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
GENERATION_TWO_ROOT = REPO_ROOT / "generation_two"
sys.path.insert(0, str(REPO_ROOT))
package = types.ModuleType("generation_two")
package.__path__ = [str(GENERATION_TWO_ROOT)]
sys.modules.setdefault("generation_two", package)

from generation_two.alpha_factory.simulation.queue_builder import build_simulation_queue


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a simulate-only Alpha Factory queue without API calls.")
    parser.add_argument("--max-items", type=int, default=500)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    summary = build_simulation_queue(max_items=args.max_items, seed=args.seed)
    print(
        "Alpha Factory simulation queue complete: "
        f"queue_items={summary['queue_count']} "
        "simulate_only=true auto_submit_allowed=false api_calls=0 db_writes=0"
    )


if __name__ == "__main__":
    main()
