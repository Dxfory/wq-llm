"""CLI for planning A-B hybrid candidates without resolving expressions."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Optional, Sequence


ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "generation_two" / "core"
DEFAULT_PAIR_PLAN = str(ROOT / "generation_two" / "memory" / "ab_pair_plan.jsonl")
DEFAULT_OUT = str(ROOT / "generation_two" / "memory" / "ab_hybrid_candidates.jsonl")


def _load_sidecar_module(name: str):
    path = CORE_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_planner = _load_sidecar_module("ab_hybrid_planner")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Plan A-B hybrid candidate structures without final expressions.")
    parser.add_argument("--pair-plan", default=DEFAULT_PAIR_PLAN, help="Input A-B pair plan JSONL path")
    parser.add_argument("--out", default=DEFAULT_OUT, help="Output hybrid candidate JSONL path")
    parser.add_argument("--max-candidates", type=int, default=100, help="Maximum candidate records to write")
    parser.add_argument(
        "--modes",
        default="weak_gate,mild_modifier,correlation_breaker,settings_variant",
        help="Comma-separated planning modes",
    )
    parser.add_argument("--seed", type=int, default=None, help="Optional deterministic planning seed")
    parser.add_argument("--json", action="store_true", help="Print machine-readable summary")
    args = parser.parse_args(argv)

    pairs, load_stats = _planner.load_pair_plan(args.pair_plan)
    modes = [item.strip() for item in args.modes.split(",") if item.strip()]
    candidates, plan_stats = _planner.plan_hybrid_candidates(
        pairs,
        modes=modes,
        max_candidates=args.max_candidates,
        seed=args.seed,
    )
    out_path = _planner.write_jsonl(args.out, candidates)
    summary = {
        "pair_plan": args.pair_plan,
        "out": str(out_path),
        "pair_records_read": load_stats["records_read"],
        "hybrid_candidates_written": len(candidates),
        "skipped_malformed_lines": load_stats["malformed_lines"],
        "duplicate_pairs_skipped": load_stats["duplicate_pairs_skipped"],
        "duplicate_candidates_skipped": plan_stats["duplicate_candidates_skipped"],
        "skipped_missing_a_expression": plan_stats["skipped_missing_a_expression"],
        "skipped_missing_b_expression": plan_stats["skipped_missing_b_expression"],
        "missing_pair_plan": load_stats["missing_file"],
        "empty_pair_plan": load_stats["empty_file"],
    }

    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print(format_summary(summary))
    return 0


def format_summary(summary) -> str:
    lines = [
        "A-B Hybrid Candidate Summary",
        f"Pair records read: {summary['pair_records_read']}",
        f"Hybrid candidates written: {summary['hybrid_candidates_written']}",
        f"Skipped malformed lines: {summary['skipped_malformed_lines']}",
        f"Duplicate pairs skipped: {summary['duplicate_pairs_skipped']}",
        f"Duplicate candidates skipped: {summary['duplicate_candidates_skipped']}",
        f"Skipped missing A expressions: {summary['skipped_missing_a_expression']}",
        f"Skipped missing B expressions: {summary['skipped_missing_b_expression']}",
        f"Out: {summary['out']}",
    ]
    if summary["missing_pair_plan"]:
        lines.append("Status: pair plan missing; wrote empty candidate file")
    if summary["empty_pair_plan"]:
        lines.append("Status: pair plan empty; wrote empty candidate file")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
