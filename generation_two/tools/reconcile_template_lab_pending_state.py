"""CLI for P11B local-only Template Lab pending reconciliation."""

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
    DEFAULT_NEXT_BATCH_MANIFEST,
    DEFAULT_NEXT_BATCH_STATE,
    DEFAULT_PROVENANCE_AUDIT,
    DEFAULT_RECONCILIATION_AUDIT,
    DEFAULT_RECONCILIATION_REPORT,
    DEFAULT_RECONCILIATION_STATE,
    DEFAULT_REGISTRY,
    DEFAULT_SIMULATION_RESULTS_DIR,
    DEFAULT_SIMULATION_STATE,
    DEFAULT_TRUSTED_RESULT_INDEX,
    reconcile_pending_state,
    write_pending_reconciliation_outputs,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Reconcile Template Lab pending state from local files only.")
    parser.add_argument("--simulation-state", default=str(DEFAULT_SIMULATION_STATE))
    parser.add_argument("--simulation-results-dir", default=str(DEFAULT_SIMULATION_RESULTS_DIR))
    parser.add_argument("--registry", default=str(DEFAULT_REGISTRY))
    parser.add_argument("--trusted-result-index", default=str(DEFAULT_TRUSTED_RESULT_INDEX))
    parser.add_argument("--collision-quarantine", default=str(DEFAULT_COLLISION_QUARANTINE))
    parser.add_argument("--provenance-audit", default=str(DEFAULT_PROVENANCE_AUDIT))
    parser.add_argument("--next-batch-state", default=str(DEFAULT_NEXT_BATCH_STATE))
    parser.add_argument("--next-batch-manifest", default=str(DEFAULT_NEXT_BATCH_MANIFEST))
    parser.add_argument("--out-state", default=str(DEFAULT_RECONCILIATION_STATE))
    parser.add_argument("--out-audit", default=str(DEFAULT_RECONCILIATION_AUDIT))
    parser.add_argument("--out-report", default=str(DEFAULT_RECONCILIATION_REPORT))
    parser.add_argument("--no-registry-update", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    result = reconcile_pending_state(
        simulation_state_path=args.simulation_state,
        simulation_results_dir=args.simulation_results_dir,
        registry_path=args.registry,
        trusted_result_index_path=args.trusted_result_index,
        collision_quarantine_path=args.collision_quarantine,
        provenance_audit_path=args.provenance_audit,
        next_batch_state_path=args.next_batch_state,
        next_batch_manifest_path=args.next_batch_manifest,
        update_registry=not args.no_registry_update,
    )
    outputs = write_pending_reconciliation_outputs(
        result,
        state_path=args.out_state,
        audit_path=args.out_audit,
        report_path=args.out_report,
    )
    state = result["state"]
    print(f"Pending reconciliation state: {outputs['state']}")
    print(f"Pending reconciliation audit: {outputs['audit']}")
    print(f"Pending reconciliation report: {outputs['report']}")
    print(f"Active pending before: {state['active_pending_count_before']}")
    print(f"Active pending after: {state['active_pending_count_after']}")
    print(f"WorldQuant API called: {state['worldquant_api_called']}")
    print(f"Simulation submit called: {state['simulation_submit_called']}")
    print(f"Simulation poll called: {state['simulation_poll_called']}")
    print(f"Submit Alpha called: {state['submit_alpha_called']}")
    print(f"DB modified: {state['database_modified']}")
    if args.verbose:
        for row in result["audit_rows"]:
            print(f"{row['queue_id']}: {row['classification']} - {row['reason']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
