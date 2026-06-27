"""Apply P11C manual local pending decisions."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence


ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "generation_two" / "core"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from template_lab_pending_decision import (  # noqa: E402
    DEFAULT_APPLIED,
    DEFAULT_AUDIT,
    DEFAULT_DECISIONS,
    DEFAULT_RECONCILIATION_STATE,
    DEFAULT_REPORT,
    apply_pending_decisions,
    write_pending_decision_outputs,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Apply Template Lab pending decisions locally.")
    parser.add_argument("--decisions", default=str(DEFAULT_DECISIONS))
    parser.add_argument("--reconciliation-state", default=str(DEFAULT_RECONCILIATION_STATE))
    parser.add_argument("--out-applied", default=str(DEFAULT_APPLIED))
    parser.add_argument("--out-audit", default=str(DEFAULT_AUDIT))
    parser.add_argument("--out-report", default=str(DEFAULT_REPORT))
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    applied = apply_pending_decisions(
        decisions_path=args.decisions,
        reconciliation_state_path=args.reconciliation_state,
    )
    outputs = write_pending_decision_outputs(
        applied,
        applied_path=args.out_applied,
        audit_path=args.out_audit,
        report_path=args.out_report,
    )
    print(f"Pending decisions applied: {outputs['applied']}")
    print(f"Pending decision audit: {outputs['audit']}")
    print(f"Pending decision report: {outputs['report']}")
    print(f"Valid: {applied['valid']}")
    print(f"Rows allowed to continue local readiness: {len(applied['rows_allowed_to_continue_local_readiness'])}")
    print(f"Rows still blocking: {len(applied['still_blocking_queue_ids'])}")
    print("WorldQuant API called: False")
    print("Simulation submit/poll called: False")
    print("Submit Alpha called: False")
    print("LLM called: False")
    print("DB modified: False")
    if args.verbose:
        for row in applied.get("decisions", []):
            print(f"{row['queue_id']}: {row['decision']} blocking={row['still_blocks_local_readiness']}")
        for error in applied.get("errors", []):
            print(f"ERROR: {error}")
    return 0 if applied["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
