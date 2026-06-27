"""Run P9D Template Lab result provenance audit."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence


ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "generation_two" / "core"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from template_lab_result_provenance import (  # noqa: E402
    DEFAULT_BALANCED_QUEUE,
    DEFAULT_DEDUPED_CANDIDATES,
    DEFAULT_NEXT_BATCH_AUDIT,
    DEFAULT_NEXT_BATCH_CHUNKS_DIR,
    DEFAULT_NEXT_BATCH_QUEUE_GLOB,
    DEFAULT_NEXT_BATCH_REGISTRY,
    DEFAULT_OUT_AUDIT,
    DEFAULT_OUT_QUARANTINE,
    DEFAULT_OUT_REPORT,
    DEFAULT_OUT_TRUSTED_INDEX,
    DEFAULT_RESULTS_DIR,
    DEFAULT_STATE_FILE,
    audit_template_lab_result_provenance,
    write_provenance_outputs,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Audit Template Lab result provenance and queue-id collisions.")
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--state-file", default=str(DEFAULT_STATE_FILE))
    parser.add_argument("--next-batch-queue-glob", default=DEFAULT_NEXT_BATCH_QUEUE_GLOB)
    parser.add_argument("--next-batch-chunks-dir", default=str(DEFAULT_NEXT_BATCH_CHUNKS_DIR))
    parser.add_argument("--balanced-queue", default=str(DEFAULT_BALANCED_QUEUE))
    parser.add_argument("--deduped-candidates", default=str(DEFAULT_DEDUPED_CANDIDATES))
    parser.add_argument("--next-batch-audit", default=str(DEFAULT_NEXT_BATCH_AUDIT))
    parser.add_argument("--next-batch-registry", default=str(DEFAULT_NEXT_BATCH_REGISTRY))
    parser.add_argument("--out-audit", default=str(DEFAULT_OUT_AUDIT))
    parser.add_argument("--out-quarantine", default=str(DEFAULT_OUT_QUARANTINE))
    parser.add_argument("--out-trusted-index", default=str(DEFAULT_OUT_TRUSTED_INDEX))
    parser.add_argument("--out-report", default=str(DEFAULT_OUT_REPORT))
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    result = audit_template_lab_result_provenance(
        results_dir=args.results_dir,
        state_file=args.state_file,
        next_batch_queue_glob=args.next_batch_queue_glob,
        next_batch_chunks_dir=args.next_batch_chunks_dir,
        balanced_queue=args.balanced_queue,
        deduped_candidates=args.deduped_candidates,
        next_batch_audit=args.next_batch_audit,
        next_batch_registry=args.next_batch_registry,
    )
    outputs = write_provenance_outputs(
        result,
        out_audit=args.out_audit,
        out_quarantine=args.out_quarantine,
        out_trusted_index=args.out_trusted_index,
        out_report=args.out_report,
    )
    summary = result["summary"]
    print(f"Provenance audit: {outputs['audit']}")
    print(f"Collision quarantine: {outputs['quarantine']}")
    print(f"Trusted index: {outputs['trusted_index']}")
    print(f"Report: {outputs['report']}")
    print(f"Rows scanned: {summary['rows_scanned']}")
    print(f"Trusted rows: {summary['trusted_rows']}")
    print(f"Quarantined rows: {summary['quarantined_rows']}")
    print(f"Contaminated queue ids: {', '.join(summary['contaminated_queue_ids']) if summary['contaminated_queue_ids'] else 'none'}")
    print(f"Trusted recovered queue ids: {', '.join(summary['trusted_recovered_queue_ids']) if summary['trusted_recovered_queue_ids'] else 'none'}")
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
