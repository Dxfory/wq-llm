"""Build P10 deduped Template Lab candidate artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence


ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "generation_two" / "core"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from template_lab_factor_dedup import (  # noqa: E402
    DEFAULT_BALANCED_QUEUE,
    DEFAULT_DASHBOARD_JSON,
    DEFAULT_EVOLVED_CANDIDATES,
    DEFAULT_EVOLVED_SEED_POOL,
    DEFAULT_FIELD_LEADERBOARD,
    DEFAULT_GLOBAL_RESULTS,
    DEFAULT_LLM_CONTEXT,
    DEFAULT_LLM_RECOMMENDATIONS,
    DEFAULT_OUT_AUDIT,
    DEFAULT_OUT_CANDIDATES,
    DEFAULT_OUT_FAMILY_INDEX,
    DEFAULT_OUT_REPORT,
    DEFAULT_OUT_STATE,
    DEFAULT_TEMPLATE_LEADERBOARD,
    DEFAULT_TRANSFORM_LEADERBOARD,
    FactorDedupError,
    build_template_lab_factor_dedup,
    write_template_lab_factor_dedup_outputs,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build sidecar P10 deduped Template Lab candidates.")
    parser.add_argument("--evolved-candidates", default=str(DEFAULT_EVOLVED_CANDIDATES))
    parser.add_argument("--evolved-seed-pool", default=str(DEFAULT_EVOLVED_SEED_POOL))
    parser.add_argument("--global-results", default=str(DEFAULT_GLOBAL_RESULTS))
    parser.add_argument("--dashboard-json", default=str(DEFAULT_DASHBOARD_JSON))
    parser.add_argument("--template-leaderboard", default=str(DEFAULT_TEMPLATE_LEADERBOARD))
    parser.add_argument("--field-leaderboard", default=str(DEFAULT_FIELD_LEADERBOARD))
    parser.add_argument("--transform-leaderboard", default=str(DEFAULT_TRANSFORM_LEADERBOARD))
    parser.add_argument("--balanced-queue", default=str(DEFAULT_BALANCED_QUEUE))
    parser.add_argument("--llm-recommendations", default=str(DEFAULT_LLM_RECOMMENDATIONS))
    parser.add_argument("--llm-context", default=str(DEFAULT_LLM_CONTEXT))
    parser.add_argument("--out-candidates", default=str(DEFAULT_OUT_CANDIDATES))
    parser.add_argument("--out-family-index", default=str(DEFAULT_OUT_FAMILY_INDEX))
    parser.add_argument("--out-audit", default=str(DEFAULT_OUT_AUDIT))
    parser.add_argument("--out-state", default=str(DEFAULT_OUT_STATE))
    parser.add_argument("--out-report", default=str(DEFAULT_OUT_REPORT))
    parser.add_argument("--max-per-field", type=int, default=3)
    parser.add_argument("--max-per-field-family", type=int, default=5)
    parser.add_argument("--max-per-template", type=int, default=5)
    parser.add_argument("--max-per-transform-signature", type=int, default=6)
    parser.add_argument("--max-per-parent-template", type=int, default=5)
    parser.add_argument("--near-duplicate-threshold", type=float, default=0.85)
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        result = build_template_lab_factor_dedup(
            evolved_candidates=args.evolved_candidates,
            evolved_seed_pool=args.evolved_seed_pool,
            global_results=args.global_results,
            dashboard_json=args.dashboard_json,
            template_leaderboard=args.template_leaderboard,
            field_leaderboard=args.field_leaderboard,
            transform_leaderboard=args.transform_leaderboard,
            balanced_queue=args.balanced_queue,
            llm_recommendations=args.llm_recommendations,
            llm_context=args.llm_context,
            max_per_field=max(1, args.max_per_field),
            max_per_field_family=max(1, args.max_per_field_family),
            max_per_template=max(1, args.max_per_template),
            max_per_transform_signature=max(1, args.max_per_transform_signature),
            max_per_parent_template=max(1, args.max_per_parent_template),
            near_duplicate_threshold=max(0.0, min(1.0, args.near_duplicate_threshold)),
        )
    except FactorDedupError as exc:
        print(f"P10 failed safely: {exc}")
        return 1
    outputs = write_template_lab_factor_dedup_outputs(
        result,
        out_candidates=args.out_candidates,
        out_family_index=args.out_family_index,
        out_audit=args.out_audit,
        out_state=args.out_state,
        out_report=args.out_report,
    )
    state = result["state"]
    print(f"Deduped candidates written: {outputs['deduped_candidates']}")
    print(f"Factor family index written: {outputs['family_index']}")
    print(f"Similarity audit written: {outputs['similarity_audit']}")
    print(f"Input candidates: {state['input_candidates']}")
    print(f"Safe candidates: {state['safe_candidates']}")
    print(f"Kept candidates: {state['kept_candidates']}")
    print(f"Removed duplicates: {state['removed_duplicates']}")
    print(f"Removed near duplicates: {state['removed_near_duplicates']}")
    print(f"Removed concentration: {state['removed_concentration']}")
    print(f"Removed unsafe: {state['removed_unsafe']}")
    print(f"Weak-family cautious keeps: {state['weak_family_keep_cautious']}")
    print("LLM called: false")
    print("API called: false")
    print("WorldQuant API called: false")
    print("Simulation submit/poll called: false")
    print("Submit Alpha called: false")
    print("DB modified: false")
    if args.verbose:
        print(f"State: {outputs['state']}")
        print(f"Report: {outputs['report']}")
        print("Next phase: P9 Next Batch Selector")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
