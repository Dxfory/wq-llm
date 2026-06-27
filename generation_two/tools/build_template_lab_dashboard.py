"""Build the read-only Template Lab mining dashboard."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence


ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "generation_two" / "core"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from template_lab_dashboard import (  # noqa: E402
    DEFAULT_BALANCED_QUEUE,
    DEFAULT_CHUNKS_DIR,
    DEFAULT_OUT_FIELD_CSV,
    DEFAULT_OUT_GLOBAL_CSV,
    DEFAULT_OUT_JSON,
    DEFAULT_OUT_MD,
    DEFAULT_OUT_TEMPLATE_CSV,
    DEFAULT_OUT_TRANSFORM_CSV,
    DEFAULT_REPORTS_DIR,
    DEFAULT_RESULTS_DIR,
    DEFAULT_COLLISION_QUARANTINE,
    DEFAULT_TRUSTED_RESULT_INDEX,
    build_template_lab_dashboard,
    write_dashboard_outputs,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build the read-only Template Lab mining dashboard.")
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--reports-dir", default=str(DEFAULT_REPORTS_DIR))
    parser.add_argument("--chunks-dir", default=str(DEFAULT_CHUNKS_DIR))
    parser.add_argument("--balanced-queue", default=str(DEFAULT_BALANCED_QUEUE))
    parser.add_argument("--out-md", default=str(DEFAULT_OUT_MD))
    parser.add_argument("--out-json", default=str(DEFAULT_OUT_JSON))
    parser.add_argument("--out-global-csv", default=str(DEFAULT_OUT_GLOBAL_CSV))
    parser.add_argument("--out-template-csv", default=str(DEFAULT_OUT_TEMPLATE_CSV))
    parser.add_argument("--out-field-csv", default=str(DEFAULT_OUT_FIELD_CSV))
    parser.add_argument("--out-transform-csv", default=str(DEFAULT_OUT_TRANSFORM_CSV))
    parser.add_argument("--trusted-result-index", default=str(DEFAULT_TRUSTED_RESULT_INDEX))
    parser.add_argument("--collision-quarantine", default=str(DEFAULT_COLLISION_QUARANTINE))
    parser.add_argument("--min-evidence", type=int, default=3)
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    dashboard = build_template_lab_dashboard(
        results_dir=args.results_dir,
        reports_dir=args.reports_dir,
        chunks_dir=args.chunks_dir,
        balanced_queue=args.balanced_queue,
        trusted_result_index=args.trusted_result_index,
        collision_quarantine=args.collision_quarantine,
        min_evidence=max(1, args.min_evidence),
    )
    outputs = write_dashboard_outputs(
        dashboard,
        out_md=args.out_md,
        out_json=args.out_json,
        out_global_csv=args.out_global_csv,
        out_template_csv=args.out_template_csv,
        out_field_csv=args.out_field_csv,
        out_transform_csv=args.out_transform_csv,
    )
    executive = dashboard["executive_summary"]
    recommendation = dashboard["recommendation"]
    print(f"Template Lab dashboard written: {outputs['markdown']}")
    print(f"Total candidates observed: {executive['total_unique_queue_ids_observed']}")
    print(f"Simulation successes: {executive['simulation_successes']}")
    print(f"Quality rejects: {executive['quality_reject_count']}")
    print(f"Submit review: {executive['submit_review_count']}")
    print(f"Provenance audit loaded: {executive.get('provenance_audit_loaded', False)}")
    print(f"Untrusted rows excluded: {executive.get('untrusted_rows_excluded', 0)}")
    print(f"Best Sharpe: {executive['best_sharpe']}")
    print(f"Best Fitness: {executive['best_fitness']}")
    print(f"Recommended action: {recommendation['mode']} - {recommendation['action']}")
    if args.verbose:
        print(f"JSON: {outputs['json']}")
        print(f"Global CSV: {outputs['global_csv']}")
        print(f"Template CSV: {outputs['template_csv']}")
        print(f"Field CSV: {outputs['field_csv']}")
        print(f"Transform CSV: {outputs['transform_csv']}")
        print("API called: false")
        print("Submit Alpha called: false")
        print("DB modified: false")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
