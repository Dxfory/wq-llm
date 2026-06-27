"""Build P13 Template Lab field-family index."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence


ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "generation_two" / "core"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from template_lab_field_family import (  # noqa: E402
    DEFAULT_COLLISION_QUARANTINE,
    DEFAULT_DEDUPED_CANDIDATES,
    DEFAULT_DEDUP_STATE,
    DEFAULT_EVOLUTION_STATE,
    DEFAULT_FIELD_LEADERBOARD,
    DEFAULT_GLOBAL_RESULTS,
    DEFAULT_LLM_CONTEXT,
    DEFAULT_LLM_RECOMMENDATIONS,
    DEFAULT_NEXT_BATCH_CHUNKS_GLOB,
    DEFAULT_NEXT_BATCH_QUEUE_GLOB,
    DEFAULT_NEXT_BATCH_STATE,
    DEFAULT_OUT_AUDIT,
    DEFAULT_OUT_INDEX,
    DEFAULT_OUT_REPORT,
    DEFAULT_OUT_SUMMARY,
    DEFAULT_PROVENANCE_AUDIT,
    DEFAULT_RESEARCH_STATE,
    DEFAULT_TEMPLATE_LEADERBOARD,
    DEFAULT_TRANSFORM_LEADERBOARD,
    DEFAULT_TRUSTED_INDEX,
    build_template_lab_field_family_index,
    write_field_family_outputs,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build local Template Lab field-family index.")
    parser.add_argument("--global-results", default=str(DEFAULT_GLOBAL_RESULTS))
    parser.add_argument("--field-leaderboard", default=str(DEFAULT_FIELD_LEADERBOARD))
    parser.add_argument("--template-leaderboard", default=str(DEFAULT_TEMPLATE_LEADERBOARD))
    parser.add_argument("--transform-leaderboard", default=str(DEFAULT_TRANSFORM_LEADERBOARD))
    parser.add_argument("--llm-context", default=str(DEFAULT_LLM_CONTEXT))
    parser.add_argument("--llm-recommendations", default=str(DEFAULT_LLM_RECOMMENDATIONS))
    parser.add_argument("--evolution-state", default=str(DEFAULT_EVOLUTION_STATE))
    parser.add_argument("--dedup-state", default=str(DEFAULT_DEDUP_STATE))
    parser.add_argument("--next-batch-state", default=str(DEFAULT_NEXT_BATCH_STATE))
    parser.add_argument("--research-state", default=str(DEFAULT_RESEARCH_STATE))
    parser.add_argument("--trusted-index", default=str(DEFAULT_TRUSTED_INDEX))
    parser.add_argument("--collision-quarantine", default=str(DEFAULT_COLLISION_QUARANTINE))
    parser.add_argument("--provenance-audit", default=str(DEFAULT_PROVENANCE_AUDIT))
    parser.add_argument("--deduped-candidates", default=str(DEFAULT_DEDUPED_CANDIDATES))
    parser.add_argument("--next-batch-queue-glob", default=DEFAULT_NEXT_BATCH_QUEUE_GLOB)
    parser.add_argument("--next-batch-chunks-glob", default=DEFAULT_NEXT_BATCH_CHUNKS_GLOB)
    parser.add_argument("--out-index", default=str(DEFAULT_OUT_INDEX))
    parser.add_argument("--out-audit", default=str(DEFAULT_OUT_AUDIT))
    parser.add_argument("--out-summary", default=str(DEFAULT_OUT_SUMMARY))
    parser.add_argument("--out-report", default=str(DEFAULT_OUT_REPORT))
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    result = build_template_lab_field_family_index(
        global_results=args.global_results,
        field_leaderboard=args.field_leaderboard,
        template_leaderboard=args.template_leaderboard,
        transform_leaderboard=args.transform_leaderboard,
        llm_context=args.llm_context,
        llm_recommendations=args.llm_recommendations,
        evolution_state=args.evolution_state,
        dedup_state=args.dedup_state,
        next_batch_state=args.next_batch_state,
        research_state=args.research_state,
        trusted_index=args.trusted_index,
        collision_quarantine=args.collision_quarantine,
        provenance_audit=args.provenance_audit,
        deduped_candidates=args.deduped_candidates,
        next_batch_queue_glob=args.next_batch_queue_glob,
        next_batch_chunks_glob=args.next_batch_chunks_glob,
    )
    outputs = write_field_family_outputs(
        result,
        out_index=args.out_index,
        out_audit=args.out_audit,
        out_summary=args.out_summary,
        out_report=args.out_report,
    )
    summary = result["summary"]
    print(f"Field family index: {outputs['index']}")
    print(f"Field family audit: {outputs['audit']}")
    print(f"Field family summary: {outputs['summary']}")
    print(f"Field family report: {outputs['report']}")
    print(f"Families detected: {summary['families_detected']}")
    print(f"Unknown family count: {summary['unknown_family_count']}")
    print("WorldQuant API called: False")
    print("LLM called: False")
    print("Simulation submit/poll called: False")
    print("Submit Alpha called: False")
    print("DB modified: False")
    if args.verbose:
        print("Overconcentrated families: " + (", ".join(summary["overconcentrated_families"]) or "none"))
        print("Positive evidence families: " + (", ".join(summary["families_with_positive_evidence"]) or "none"))
        print("Negative evidence families: " + (", ".join(summary["families_with_negative_evidence"]) or "none"))
        print("Missing inputs: " + (", ".join(summary["missing_inputs"]) or "none"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
