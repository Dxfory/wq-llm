"""Run P8A LLM Alpha Mining Brain in prompt-only or response-file mode."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence


ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "generation_two" / "core"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from template_lab_llm_brain import (  # noqa: E402
    DEFAULT_CONTEXT_JSON,
    DEFAULT_CONTEXT_MD,
    DEFAULT_FIELD_LEADERBOARD,
    DEFAULT_GLOBAL_RESULTS,
    DEFAULT_PROMPT_JSON,
    DEFAULT_PROMPT_MD,
    DEFAULT_RECOMMENDATIONS_JSON,
    DEFAULT_RECOMMENDATIONS_MD,
    DEFAULT_RESPONSE_TEMPLATE_JSON,
    DEFAULT_RESPONSE_TEMPLATE_MD,
    DEFAULT_RESPONSE_VALIDATION_REPORT_MD,
    DEFAULT_VALIDATED_RESPONSE_JSON,
    DEFAULT_TEMPLATE_LEADERBOARD,
    DEFAULT_TRANSFORM_LEADERBOARD,
    RecommendationValidationError,
    run_export_prompt_only,
    run_prompt_only,
    run_response_file_mode,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build P8A prompt and recommendations for Template Lab mining.")
    parser.add_argument("--context-json", default=str(DEFAULT_CONTEXT_JSON))
    parser.add_argument("--context-md", default=str(DEFAULT_CONTEXT_MD))
    parser.add_argument("--template-leaderboard", default=str(DEFAULT_TEMPLATE_LEADERBOARD))
    parser.add_argument("--field-leaderboard", default=str(DEFAULT_FIELD_LEADERBOARD))
    parser.add_argument("--transform-leaderboard", default=str(DEFAULT_TRANSFORM_LEADERBOARD))
    parser.add_argument("--global-results", default=str(DEFAULT_GLOBAL_RESULTS))
    parser.add_argument("--out-prompt-md", default=str(DEFAULT_PROMPT_MD))
    parser.add_argument("--out-prompt-json", default=str(DEFAULT_PROMPT_JSON))
    parser.add_argument("--out-response-template-md", default=str(DEFAULT_RESPONSE_TEMPLATE_MD))
    parser.add_argument("--out-response-template-json", default=str(DEFAULT_RESPONSE_TEMPLATE_JSON))
    parser.add_argument("--out-validated-response-json", default=str(DEFAULT_VALIDATED_RESPONSE_JSON))
    parser.add_argument("--out-validation-report-md", default=str(DEFAULT_RESPONSE_VALIDATION_REPORT_MD))
    parser.add_argument("--out-recommendations-json", default=str(DEFAULT_RECOMMENDATIONS_JSON))
    parser.add_argument("--out-recommendations-md", default=str(DEFAULT_RECOMMENDATIONS_MD))
    parser.add_argument("--llm-response-file")
    parser.add_argument("--export-prompt", action="store_true")
    parser.add_argument("--validate-response", action="store_true")
    parser.add_argument("--execute-llm", action="store_true")
    parser.add_argument("--llm-provider", choices=["openai_compatible", "ollama"], default=None)
    parser.add_argument("--llm-model", default="")
    parser.add_argument("--llm-endpoint", default="")
    parser.add_argument("--llm-api-key-env", default="")
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    _touch_read_only_options(args)
    if args.execute_llm:
        print("execute-llm mode is scaffolded but intentionally disabled in P8A. Use --llm-response-file for manual responses.")
        return 2
    try:
        if args.export_prompt and not args.llm_response_file:
            result = run_export_prompt_only(
                context_path=args.context_json,
                context_md_path=args.context_md,
                out_prompt_md=args.out_prompt_md,
                out_prompt_json=args.out_prompt_json,
            )
            paths = result["paths"]
            print(f"P8A prompt written: {paths['prompt_md']}")
            print(f"P8A response template written: {paths['response_template_md']}")
            print(f"P8A response template JSON: {paths['response_template_json']}")
            print("Recommendations overwritten: false")
            print("LLM/API called: false")
            print("WorldQuant API called: false")
            print("Simulation submit/poll called: false")
            print("Submit Alpha called: false")
            print("DB modified: false")
            if args.verbose:
                print(f"Prompt JSON: {paths['prompt_json']}")
                print(f"Response input example: {paths['response_input_example']}")
                print("Next action: paste prompt into real LLM and save response JSON")
            return 0
        if args.llm_response_file:
            result = run_response_file_mode(
                response_file=args.llm_response_file,
                context_path=args.context_json,
                context_md_path=args.context_md,
                out_prompt_md=args.out_prompt_md,
                out_prompt_json=args.out_prompt_json,
                out_validated_json=args.out_validated_response_json,
                out_validation_report_md=args.out_validation_report_md,
                out_recommendations_json=args.out_recommendations_json,
                out_recommendations_md=args.out_recommendations_md,
            )
        else:
            result = run_prompt_only(
                context_path=args.context_json,
                context_md_path=args.context_md,
                out_prompt_md=args.out_prompt_md,
                out_prompt_json=args.out_prompt_json,
                out_recommendations_json=args.out_recommendations_json,
                out_recommendations_md=args.out_recommendations_md,
            )
    except (FileNotFoundError, RecommendationValidationError) as exc:
        print(f"P8A failed safely: {exc}")
        return 1

    recommendations = result["recommendations"]
    paths = result["paths"]
    print(f"P8A prompt written: {paths['prompt_md']}")
    print(f"P8A recommendations written: {paths['recommendations_md']}")
    print(f"Recommendation source: {recommendations['metadata'].get('source', 'unknown')}")
    print(f"Template actions: {len(recommendations.get('template_actions', []))}")
    print(f"Field actions: {len(recommendations.get('field_actions', []))}")
    print(f"Transform actions: {len(recommendations.get('transform_actions', []))}")
    print(f"Candidate template ideas: {len(recommendations.get('candidate_template_ideas', []))}")
    print("LLM/API called: false")
    print("WorldQuant API called: false")
    print("Simulation submit/poll called: false")
    print("Submit Alpha called: false")
    print("DB modified: false")
    if args.verbose:
        print(f"Prompt JSON: {paths['prompt_json']}")
        if "validated_response_json" in paths:
            print(f"Validated response JSON: {paths['validated_response_json']}")
            print(f"Validation report: {paths['validation_report_md']}")
        print(f"Recommendations JSON: {paths['recommendations_json']}")
        print("Next phase: P8B Result-aware Template Evolution")
    return 0


def _touch_read_only_options(args: argparse.Namespace) -> None:
    # These paths are intentionally accepted for interface completeness. P8A uses
    # the compact context as the authoritative source and does not mutate inputs.
    _ = (
        args.template_leaderboard,
        args.field_leaderboard,
        args.transform_leaderboard,
        args.global_results,
        args.llm_provider,
        args.llm_model,
        args.llm_endpoint,
        args.llm_api_key_env,
    )


if __name__ == "__main__":
    raise SystemExit(main())
