from __future__ import annotations

import sys
import types
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
GENERATION_TWO_ROOT = REPO_ROOT / "generation_two"
sys.path.insert(0, str(REPO_ROOT))
package = types.ModuleType("generation_two")
package.__path__ = [str(GENERATION_TWO_ROOT)]
sys.modules.setdefault("generation_two", package)

from generation_two.alpha_factory.memory.result_importer import import_existing_results


def main() -> None:
    summary = import_existing_results()
    print(
        "Alpha Factory import complete: "
        f"raw_candidates={summary['raw_candidate_count']} "
        f"rejected_memory={summary['rejected_memory_count']} "
        "auto_submit_allowed=false"
    )


if __name__ == "__main__":
    main()
