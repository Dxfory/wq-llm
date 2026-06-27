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

from generation_two.alpha_factory.simulation.chunk_exporter import export_simulation_chunks


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export Alpha Factory simulation queue into safe headless-runner chunks."
    )
    parser.add_argument("--chunk-size", type=int, default=5)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    summary = export_simulation_chunks(chunk_size=args.chunk_size, seed=args.seed)
    print(
        "Alpha Factory simulation chunks exported: "
        f"queue_count={summary['queue_count']} "
        f"chunk_count={summary['chunk_count']} "
        f"chunk_size={summary['chunk_size']} "
        "auto_submit_allowed=false api_calls=0 submit_alpha_calls=0 db_writes=0"
    )
    for path in summary["first_5_chunk_paths"]:
        print(f"chunk: {path}")


if __name__ == "__main__":
    main()
