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

from generation_two.alpha_factory.memory.result_store import import_simulation_results
from generation_two.alpha_factory.memory.factor_pool import build_validated_pool
from generation_two.alpha_factory.scoring.shortlist_builder import build_submit_shortlist


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Import local Alpha Factory simulation result exports without API calls or DB writes."
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        type=Path,
        help="JSON, JSONL, or CSV result exports to import. Defaults to known Alpha Factory and old-runner files.",
    )
    parser.add_argument(
        "--skip-pool-update",
        action="store_true",
        help="Only normalize simulation_results.jsonl; do not update pool, reject memory, or shortlist reports.",
    )
    args = parser.parse_args()

    summary = import_simulation_results(input_paths=args.inputs or None)
    pool_summary = None
    shortlist_summary = None
    if not args.skip_pool_update:
        pool_summary = build_validated_pool()
        shortlist_summary = build_submit_shortlist()
    print(
        "Alpha Factory simulation result import complete: "
        f"new_results={summary['new_result_records']} "
        f"stored_results={summary['stored_result_records']} "
        f"validated_factors={pool_summary['validated_factor_count'] if pool_summary else 'skipped'} "
        f"submit_shortlist={shortlist_summary['submit_shortlist_count'] if shortlist_summary else 'skipped'} "
        "auto_submit_allowed=false api_calls=0 db_writes=0"
    )


if __name__ == "__main__":
    main()
