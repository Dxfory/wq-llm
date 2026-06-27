"""Build P8B evolved Template Lab seed pool and candidate artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence


ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "generation_two" / "core"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from template_lab_template_evolution import (  # noqa: E402
    DEFAULT_BALANCED_QUEUE,
    DEFAULT_DASHBOARD_JSON,
    DEFAULT_FIELD_LEADERBOARD,
    DEFAULT_GLOBAL_RESULTS,
    DEFAULT_LLM_CONTEXT,
    DEFAULT_OUT_CANDIDATES,
    DEFAULT_OUT_REPORT,
    DEFAULT_OUT_SEED_POOL,
    DEFAULT_OUT_STATE,
    DEFAULT_RECOMMENDATIONS,
    DEFAULT_SEED_POOL,
    DEFAULT_TEMPLATE_LEADERBOARD,
    DEFAULT_TRANSFORM_LEADERBOARD,
    TemplateEvolutionError,
    build_template_lab_evolution,
    write_template_lab_evolution_outputs,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build sidecar evolved Template Lab candidates from P8A recommendations.")
    parser.add_argument("--recommendations", default=str(DEFAULT_RECOMMENDATIONS))
    parser.add_argument("--llm-context", default=str(DEFAULT_LLM_CONTEXT))
    parser.add_argument("--dashboard-json", default=str(DEFAULT_DASHBOARD_JSON))
    parser.add_argument("--global-results", default=str(DEFAULT_GLOBAL_RESULTS))
    parser.add_argument("--template-leaderboard", default=str(DEFAULT_TEMPLATE_LEADERBOARD))
    parser.add_argument("--field-leaderboard", default=str(DEFAULT_FIELD_LEADERBOARD))
    parser.add_argument("--transform-leaderboard", default=str(DEFAULT_TRANSFORM_LEADERBOARD))
    parser.add_argument("--seed-pool", default=str(DEFAULT_SEED_POOL))
    parser.add_argument("--balanced-queue", default=str(DEFAULT_BALANCED_QUEUE))
    parser.add_argument("--out-seed-pool", default=str(DEFAULT_OUT_SEED_POOL))
    parser.add_argument("--out-candidates", default=str(DEFAULT_OUT_CANDIDATES))
    parser.add_argument("--out-state", default=str(DEFAULT_OUT_STATE))
    parser.add_argument("--out-report", default=str(DEFAULT_OUT_REPORT))
    parser.add_argument("--min-evidence", type=int, default=3)
    parser.add_argument("--max-candidates", type=int, default=200)
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        result = build_template_lab_evolution(
            recommendations=args.recommendations,
            llm_context=args.llm_context,
            dashboard_json=args.dashboard_json,
            global_results=args.global_results,
            template_leaderboard=args.template_leaderboard,
            field_leaderboard=args.field_leaderboard,
            transform_leaderboard=args.transform_leaderboard,
            seed_pool=args.seed_pool,
            balanced_queue=args.balanced_queue,
            min_evidence=max(1, args.min_evidence),
            max_candidates=max(0, args.max_candidates),
        )
    except TemplateEvolutionError as exc:
        print(f"P8B failed safely: {exc}")
        return 1
    outputs = write_template_lab_evolution_outputs(
        result,
        out_seed_pool=args.out_seed_pool,
        out_candidates=args.out_candidates,
        out_state=args.out_state,
        out_report=args.out_report,
    )
    state = result["state"]
    print(f"Evolved seed pool written: {outputs['evolved_seed_pool']}")
    print(f"Evolved candidates written: {outputs['evolved_candidates']}")
    print(f"Templates loaded: {state['templates_loaded']}")
    print(f"Template actions processed: {state['template_actions_processed']}")
    print(f"Evolved templates written: {state['evolved_templates_written']}")
    print(f"Evolved candidates written count: {state['evolved_candidates_written']}")
    print(f"Blocked candidates: {state['blocked_candidates']}")
    print(f"Recommendation source: {state['recommendation_source']}")
    print("LLM called: false")
    print("API called: false")
    print("WorldQuant API called: false")
    print("Submit Alpha called: false")
    print("DB modified: false")
    if args.verbose:
        print(f"State: {outputs['state']}")
        print(f"Report: {outputs['report']}")
        print("Next phase: P10 Factor Family Dedup / Similarity / Overfit Control")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
