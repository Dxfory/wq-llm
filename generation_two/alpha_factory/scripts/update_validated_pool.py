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

from generation_two.alpha_factory.memory.factor_pool import build_validated_pool


def main() -> None:
    summary = build_validated_pool()
    print(
        "Alpha Factory validated pool update complete: "
        f"validated_factors={summary['validated_factor_count']} "
        f"rejected_memory={summary['rejected_memory_count']} "
        f"skipped={summary['skipped_count']} "
        "auto_submit_allowed=false"
    )


if __name__ == "__main__":
    main()
