"""Recover active pending P9 next-batch queue rows for poll-only resume."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence


ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "generation_two" / "core"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from template_lab_next_batch_registry import (  # noqa: E402
    DEFAULT_RECOVERY_QUEUE,
    DEFAULT_RECOVERY_REPORT,
    DEFAULT_SIMULATION_STATE,
    DEFAULT_SIMULATION_RESULTS_DIR,
    build_recovery_queue,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Recover pending Template Lab next-batch rows.")
    parser.add_argument("--simulation-state", default=str(DEFAULT_SIMULATION_STATE))
    parser.add_argument("--simulation-results-dir", default=str(DEFAULT_SIMULATION_RESULTS_DIR))
    parser.add_argument("--out-queue", default=str(DEFAULT_RECOVERY_QUEUE))
    parser.add_argument("--out-report", default=str(DEFAULT_RECOVERY_REPORT))
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    result = build_recovery_queue(
        simulation_state_path=args.simulation_state,
        simulation_results_dir=args.simulation_results_dir,
        out_queue=args.out_queue,
        out_report=args.out_report,
    )
    print(f"Recovery queue: {result['queue_path']}")
    print(f"Recovery report: {result['report_path']}")
    print(f"Recovered pending queue_ids: {[row.get('queue_id') for row in result['queue_rows']]}")
    print("LLM/API called: false")
    print("WorldQuant API called: false")
    print("Simulation submit/poll called: false")
    print("Submit Alpha called: false")
    print("DB modified: false")
    if args.verbose:
        print(result["report"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
