"""Build the P7B LLM-ready Template Lab context package."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence


ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "generation_two" / "core"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from template_lab_llm_context import (  # noqa: E402
    DEFAULT_AUTO_LOOP_STATE,
    DEFAULT_AUTO_LOOP_SUMMARY,
    DEFAULT_DASHBOARD_JSON,
    DEFAULT_DASHBOARD_MD,
    DEFAULT_FIELD_LEADERBOARD,
    DEFAULT_GLOBAL_RESULTS,
    DEFAULT_OUT_JSON,
    DEFAULT_OUT_MD,
    DEFAULT_TEMPLATE_LEADERBOARD,
    DEFAULT_TRANSFORM_LEADERBOARD,
    build_template_lab_llm_context,
    write_template_lab_llm_context,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build compact LLM-ready context from Template Lab dashboard outputs.")
    parser.add_argument("--dashboard-json", default=str(DEFAULT_DASHBOARD_JSON))
    parser.add_argument("--dashboard-md", default=str(DEFAULT_DASHBOARD_MD))
    parser.add_argument("--global-results", default=str(DEFAULT_GLOBAL_RESULTS))
    parser.add_argument("--template-leaderboard", default=str(DEFAULT_TEMPLATE_LEADERBOARD))
    parser.add_argument("--field-leaderboard", default=str(DEFAULT_FIELD_LEADERBOARD))
    parser.add_argument("--transform-leaderboard", default=str(DEFAULT_TRANSFORM_LEADERBOARD))
    parser.add_argument("--auto-loop-state", default=str(DEFAULT_AUTO_LOOP_STATE))
    parser.add_argument("--auto-loop-summary", default=str(DEFAULT_AUTO_LOOP_SUMMARY))
    parser.add_argument("--out-json", default=str(DEFAULT_OUT_JSON))
    parser.add_argument("--out-md", default=str(DEFAULT_OUT_MD))
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--min-evidence", type=int, default=3)
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    context = build_template_lab_llm_context(
        dashboard_json=args.dashboard_json,
        dashboard_md=args.dashboard_md,
        global_results=args.global_results,
        template_leaderboard=args.template_leaderboard,
        field_leaderboard=args.field_leaderboard,
        transform_leaderboard=args.transform_leaderboard,
        auto_loop_state=args.auto_loop_state,
        auto_loop_summary=args.auto_loop_summary,
        top_n=max(1, args.top_n),
        min_evidence=max(1, args.min_evidence),
    )
    outputs = write_template_lab_llm_context(context, out_json=args.out_json, out_md=args.out_md)
    metadata = context["metadata"]
    print(f"Template Lab LLM context written: {outputs['markdown']}")
    print(f"Total candidates summarized: {metadata['total_candidates_observed']}")
    print(f"Top Sharpe: {metadata['best_sharpe']}")
    print(f"Top Fitness: {metadata['best_fitness']}")
    print(f"Exploration hypotheses: {len(context['exploration_hypotheses'])}")
    avoid_count = sum(len(context["avoid_list"].get(key, [])) for key in ("templates_to_cool_down", "fields_to_cool_down", "transforms_to_reduce"))
    print(f"Avoid/cooldown recommendations: {avoid_count}")
    print(f"Next phase: {context['machine_readable_recommendations']['next_phase']}")
    if args.verbose:
        print(f"JSON: {outputs['json']}")
        print("LLM called: false")
        print("API called: false")
        print("Submit Alpha called: false")
        print("DB modified: false")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
