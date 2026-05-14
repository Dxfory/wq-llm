"""CLI for read-only backtest result analysis."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "generation_two" / "core"


def _load_sidecar_module(name: str):
    path = CORE_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_result_analyzer = _load_sidecar_module("result_analyzer")
_alpha_memory_bank = _load_sidecar_module("alpha_memory_bank")
DEFAULT_DB_PATH = str((ROOT / _result_analyzer.DEFAULT_DB_PATH).resolve())
analyze_backtest_results = _result_analyzer.analyze_backtest_results
AlphaMemoryBank = _alpha_memory_bank.AlphaMemoryBank


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Analyze Generation Two backtest results.")
    parser.add_argument("--db", default=DEFAULT_DB_PATH, help="Path to generation_two_backtests.db")
    parser.add_argument("--update-memory", action="store_true", help="Append analyzed records to sidecar memory JSONL files")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON summary")
    args = parser.parse_args(argv)

    summary = analyze_backtest_results(args.db)

    memory_result = None
    if args.update_memory:
        memory_result = AlphaMemoryBank().write_from_summary(summary, db_path=args.db)

    if args.json:
        payload = dict(summary)
        if memory_result is not None:
            payload["memory_update"] = memory_result
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(_format_summary(summary))
        if memory_result is not None:
            print("")
            print(
                "Memory update: "
                f"{memory_result['records_added']} records added to {memory_result['memory_path']}; "
                f"{memory_result['bad_patterns_added']} bad patterns added to {memory_result['bad_patterns_path']}"
            )

    return 0


def _format_summary(summary) -> str:
    lines = [
        "Backtest Result Summary",
        f"DB: {summary.get('db_path')}",
        f"Rows: {summary.get('total_rows', 0)}",
        f"Completed: {summary.get('completed_results', 0)}",
        f"Rows with Sharpe: {summary.get('rows_with_sharpe', 0)}",
        f"Positive Sharpe: {summary.get('positive_sharpe_count', 0)}",
        f"Negative Sharpe: {summary.get('negative_sharpe_count', 0)}",
        f"Average Sharpe: {_fmt(summary.get('avg_sharpe'))}",
        f"Best Sharpe: {_fmt(summary.get('best_sharpe'))}",
        f"Worst Sharpe: {_fmt(summary.get('worst_sharpe'))}",
        f"Reverse candidates: {len(summary.get('reverse_candidates') or [])}",
    ]
    if summary.get("missing_db"):
        lines.append("Status: database missing; safe empty summary returned")
    if summary.get("missing_table"):
        lines.append("Status: backtest_results table missing; safe empty summary returned")
    errors = summary.get("errors") or []
    if errors:
        lines.append(f"Errors: {len(errors)} non-fatal issue(s)")
    return "\n".join(lines)


def _fmt(value):
    return "n/a" if value is None else f"{value:.4f}"


if __name__ == "__main__":
    raise SystemExit(main())
