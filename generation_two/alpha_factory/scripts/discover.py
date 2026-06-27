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

from generation_two.alpha_factory.discovery.candidate_generator import generate_discovery_candidates


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Alpha Factory discovery candidates without API calls.")
    parser.add_argument("--max-candidates", type=int, default=500)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    summary = generate_discovery_candidates(max_candidates=args.max_candidates, seed=args.seed)
    print(
        "Alpha Factory discovery complete: "
        f"candidates={summary['candidate_count']} "
        "auto_submit_allowed=false submit_ready=false api_calls=0 db_writes=0"
    )


if __name__ == "__main__":
    main()
