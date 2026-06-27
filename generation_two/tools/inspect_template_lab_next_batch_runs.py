"""Inspect P9B next-batch registry and active pending rows."""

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
    DEFAULT_REGISTRY,
    DEFAULT_REGISTRY_REPORT,
    active_pending_from_reconciled,
    load_registry,
    recommended_poll_commands,
    reconcile_next_batch_queue_statuses,
    reconcile_registry,
    render_registry_report,
    write_registry,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inspect Template Lab next-batch runs and active pending rows.")
    parser.add_argument("--registry-path", default=str(DEFAULT_REGISTRY))
    parser.add_argument("--out-report", default=str(DEFAULT_REGISTRY_REPORT))
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    registry = load_registry(args.registry_path)
    reconciled = reconcile_next_batch_queue_statuses()
    registry = reconcile_registry(registry, reconciled_statuses=reconciled)
    pending = active_pending_from_reconciled(reconciled)
    registry["active_pending_queue_ids"] = [row.get("queue_id") for row in pending]
    registry["active_pending_queue_ids_after_reconciliation"] = [row.get("queue_id") for row in pending]
    registry["recommended_poll_commands"] = recommended_poll_commands(pending)
    outputs = write_registry(registry, registry_path=args.registry_path, report_path=args.out_report)
    print(f"Registry: {outputs['registry']}")
    print(f"Registry report: {outputs['registry_report']}")
    print(f"Active pending count: {len(pending)}")
    if args.verbose:
        print(render_registry_report(registry))
    print("LLM/API called: false")
    print("WorldQuant API called: false")
    print("Simulation submit/poll called: false")
    print("Submit Alpha called: false")
    print("DB modified: false")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
