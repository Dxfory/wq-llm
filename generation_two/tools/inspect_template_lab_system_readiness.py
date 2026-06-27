"""Inspect P11B Template Lab local system readiness."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence


ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "generation_two" / "core"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from template_lab_pending_reconciliation import (  # noqa: E402
    DEFAULT_COLLISION_QUARANTINE,
    DEFAULT_DASHBOARD_STATE,
    DEFAULT_FULL_DRY_RUN_STATE,
    DEFAULT_PROVENANCE_AUDIT,
    DEFAULT_READINESS_REPORT,
    DEFAULT_READINESS_STATE,
    DEFAULT_PENDING_DECISIONS_APPLIED,
    DEFAULT_RECONCILIATION_STATE,
    DEFAULT_REGISTRY,
    DEFAULT_RUNTIME_MODE,
    DEFAULT_TRUSTED_RESULT_INDEX,
    build_system_readiness,
    write_system_readiness_outputs,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inspect Template Lab P11B system readiness.")
    parser.add_argument("--runtime-mode", default=str(DEFAULT_RUNTIME_MODE))
    parser.add_argument("--pending-reconciliation-state", default=str(DEFAULT_RECONCILIATION_STATE))
    parser.add_argument("--provenance-audit", default=str(DEFAULT_PROVENANCE_AUDIT))
    parser.add_argument("--registry", default=str(DEFAULT_REGISTRY))
    parser.add_argument("--full-dry-run-state", default=str(DEFAULT_FULL_DRY_RUN_STATE))
    parser.add_argument("--dashboard-state", default=str(DEFAULT_DASHBOARD_STATE))
    parser.add_argument("--trusted-result-index", default=str(DEFAULT_TRUSTED_RESULT_INDEX))
    parser.add_argument("--collision-quarantine", default=str(DEFAULT_COLLISION_QUARANTINE))
    parser.add_argument("--pending-decisions-applied", default=str(DEFAULT_PENDING_DECISIONS_APPLIED))
    parser.add_argument("--out-state", default=str(DEFAULT_READINESS_STATE))
    parser.add_argument("--out-report", default=str(DEFAULT_READINESS_REPORT))
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    state = build_system_readiness(
        runtime_mode_path=args.runtime_mode,
        pending_reconciliation_state_path=args.pending_reconciliation_state,
        provenance_audit_path=args.provenance_audit,
        registry_path=args.registry,
        full_dry_run_state_path=args.full_dry_run_state,
        dashboard_state_path=args.dashboard_state,
        trusted_result_index_path=args.trusted_result_index,
        collision_quarantine_path=args.collision_quarantine,
        pending_decisions_applied_path=args.pending_decisions_applied,
    )
    outputs = write_system_readiness_outputs(state, state_path=args.out_state, report_path=args.out_report)
    dimensions = state["readiness_dimensions"]
    print(f"System readiness state: {outputs['state']}")
    print(f"System readiness report: {outputs['report']}")
    print(f"Runtime mode: {state['runtime_safety']['mode']}")
    print(f"Submit blocked: {dimensions['submit_blocked']}")
    print(f"Poll blocked: {dimensions['poll_blocked']}")
    print(f"WorldQuant API blocked: {dimensions['worldquant_api_blocked']}")
    print(f"Submit Alpha blocked: {dimensions['submit_alpha_blocked']}")
    print(f"No active pending after reconciliation: {dimensions['no_active_pending_after_reconciliation']}")
    print(f"No local blocking pending after decisions: {dimensions['no_local_blocking_pending_after_decisions']}")
    print(f"Ready for local system development: {state['ready_for_local_system_development']}")
    print(f"Ready for future live simulation: {state['ready_for_future_live_simulation']}")
    print(f"WorldQuant API called: {state['worldquant_api_called']}")
    print(f"Simulation submit called: {state['simulation_submit_called']}")
    print(f"Simulation poll called: {state['simulation_poll_called']}")
    print(f"Submit Alpha called: {state['submit_alpha_called']}")
    print(f"DB modified: {state['database_modified']}")
    if args.verbose:
        print("Blocking rows: " + (", ".join(state["blocking_rows"]) or "none"))
        print("Deferred rows: " + (", ".join(state["deferred_pending_rows"]) or "none"))
        print("Abandoned rows: " + (", ".join(state["abandoned_pending_rows"]) or "none"))
        print("Manual review later rows: " + (", ".join(state["manual_review_later_rows"]) or "none"))
        print("Blocking reasons: " + (", ".join(state["blocking_reasons"]) or "none"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
