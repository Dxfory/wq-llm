"""Build P12 unified Template Lab research state report."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence


ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "generation_two" / "core"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from template_lab_research_state import (  # noqa: E402
    DEFAULT_OUT_JSON,
    DEFAULT_OUT_MD,
    DEFAULT_OUT_SUMMARY_JSON,
    DEFAULT_OUT_TODO,
    DEFAULT_PATHS,
    build_template_lab_research_state,
    write_template_lab_research_state_outputs,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build unified Template Lab research state report.")
    for key, path in DEFAULT_PATHS.items():
        parser.add_argument(f"--{key.replace('_', '-')}", default=str(path))
    parser.add_argument("--out-json", default=str(DEFAULT_OUT_JSON))
    parser.add_argument("--out-summary-json", default=str(DEFAULT_OUT_SUMMARY_JSON))
    parser.add_argument("--out-md", default=str(DEFAULT_OUT_MD))
    parser.add_argument("--out-todo", default=str(DEFAULT_OUT_TODO))
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    paths = {key: getattr(args, key) for key in DEFAULT_PATHS}
    state = build_template_lab_research_state(paths=paths)
    outputs = write_template_lab_research_state_outputs(
        state,
        out_json=args.out_json,
        out_summary_json=args.out_summary_json,
        out_md=args.out_md,
        out_todo=args.out_todo,
    )
    print(f"Research state JSON: {outputs['json']}")
    print(f"Research state summary JSON: {outputs['summary_json']}")
    print(f"Research state report: {outputs['markdown']}")
    print(f"Research state TODO: {outputs['todo']}")
    print(f"Runtime mode: {state['runtime_safety']['runtime_mode']}")
    print(f"Ready for local system development: {state['system_readiness'].get('ready_for_local_system_development')}")
    print(f"Ready for future live simulation: {state['system_readiness'].get('ready_for_future_live_simulation')}")
    print(f"Risk register count: {len(state['risk_register'])}")
    print("WorldQuant API called: False")
    print("LLM called: False")
    print("Simulation submit/poll called: False")
    print("Submit Alpha called: False")
    print("DB modified: False")
    if args.verbose:
        print("Missing inputs: " + (", ".join(state["missing_inputs"]) or "none"))
        print(f"Recommended next phase: {state['recommended_next_development_phase']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
