"""Validate a manual P8A LLM response JSON file."""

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
    DEFAULT_RECOMMENDATIONS_JSON,
    DEFAULT_RECOMMENDATIONS_MD,
    DEFAULT_RESPONSE_VALIDATION_REPORT_MD,
    DEFAULT_VALIDATED_RESPONSE_JSON,
    validate_response_file,
    write_validated_response_outputs,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate Template Lab manual LLM response JSON.")
    parser.add_argument("response_file")
    parser.add_argument("--context-json", default=str(DEFAULT_CONTEXT_JSON))
    parser.add_argument("--out-validated-response-json", default=str(DEFAULT_VALIDATED_RESPONSE_JSON))
    parser.add_argument("--out-validation-report-md", default=str(DEFAULT_RESPONSE_VALIDATION_REPORT_MD))
    parser.add_argument("--out-recommendations-json", default=str(DEFAULT_RECOMMENDATIONS_JSON))
    parser.add_argument("--out-recommendations-md", default=str(DEFAULT_RECOMMENDATIONS_MD))
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    validation = validate_response_file(args.response_file, source_context_path=args.context_json)
    paths = write_validated_response_outputs(
        validation,
        out_validated_json=args.out_validated_response_json,
        out_recommendations_json=args.out_recommendations_json,
        out_recommendations_md=args.out_recommendations_md,
        out_validation_report_md=args.out_validation_report_md,
    )
    print(f"Validation status: {validation['validation_status']}")
    print(f"Validation report: {paths['validation_report_md']}")
    print("LLM/API called: false")
    print("WorldQuant API called: false")
    print("Simulation submit/poll called: false")
    print("Submit Alpha called: false")
    print("DB modified: false")
    if validation["validation_status"] != "valid":
        return 1
    if args.verbose:
        print(f"Validated response JSON: {paths['validated_response_json']}")
        print(f"Recommendations JSON: {paths['recommendations_json']}")
        print("Next phase: P8B Result-aware Template Evolution")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
