"""CLI wrapper for the Template Lab auto-mining sidecar loop."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence


ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = ROOT / "generation_two" / "tools"
CORE_DIR = ROOT / "generation_two" / "core"
for module_path in (str(TOOLS_DIR), str(CORE_DIR)):
    if module_path not in sys.path:
        sys.path.insert(0, module_path)

from run_template_lab_batch_cycle import run_template_lab_batch_cycle  # noqa: E402
from template_lab_auto_loop import (  # noqa: E402
    AutoLoopConfig,
    DEFAULT_QUEUE_DIR,
    DEFAULT_RESULTS_DIR,
    DEFAULT_REPORTS_DIR,
    DEFAULT_STATE_OUT,
    DEFAULT_SUMMARY_OUT,
    run_template_lab_auto_loop,
)
from template_lab_runtime_safety import (  # noqa: E402
    DEFAULT_RUNTIME_MODE_PATH,
    RuntimeSafetyError,
    assert_poll_allowed,
    assert_submit_allowed,
    assert_worldquant_api_allowed,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the safe Template Lab auto-mining sidecar loop.")
    parser.add_argument("--queue-dir", default=str(DEFAULT_QUEUE_DIR))
    parser.add_argument("--start-chunk", default="balanced_0001")
    parser.add_argument("--max-chunks", type=int, default=1)
    parser.add_argument("--max-submit-per-cycle", type=int, default=2)
    parser.add_argument("--max-poll-per-cycle", type=int, default=5)
    parser.add_argument("--sleep-seconds", type=int, default=300)
    parser.add_argument("--max-cycles", type=int, default=1)
    parser.add_argument("--stop-on-submit-review", action="store_true")
    parser.add_argument("--stop-on-error", action="store_true")
    parser.add_argument("--allow-unknown-review", action="store_true")
    parser.add_argument("--retry-poll-failed", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    parser.add_argument("--runtime-mode", default=str(DEFAULT_RUNTIME_MODE_PATH))
    parser.add_argument("--allow-live-simulation", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--state-out", default=str(DEFAULT_STATE_OUT))
    parser.add_argument("--summary-out", default=str(DEFAULT_SUMMARY_OUT))
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--reports-dir", default=str(DEFAULT_REPORTS_DIR))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    dry_run = bool(args.dry_run or not args.execute)
    if args.execute and not dry_run:
        try:
            assert_worldquant_api_allowed(
                runtime_mode_path=args.runtime_mode,
                allow_live_simulation=bool(args.allow_live_simulation),
            )
            assert_submit_allowed(
                runtime_mode_path=args.runtime_mode,
                allow_live_simulation=bool(args.allow_live_simulation),
            )
            assert_poll_allowed(
                runtime_mode_path=args.runtime_mode,
                allow_live_simulation=bool(args.allow_live_simulation),
            )
        except RuntimeSafetyError as exc:
            print(str(exc))
            print("Submit Alpha: disabled")
            print("DB written: false")
            return 2
    config = AutoLoopConfig(
        queue_dir=Path(args.queue_dir),
        start_chunk=args.start_chunk,
        max_chunks=max(0, args.max_chunks),
        max_cycles=max(0, args.max_cycles),
        max_submit_per_cycle=max(0, args.max_submit_per_cycle),
        max_poll_per_cycle=max(0, args.max_poll_per_cycle),
        sleep_seconds=max(0, args.sleep_seconds),
        dry_run=dry_run,
        execute=bool(args.execute),
        stop_on_submit_review=bool(args.stop_on_submit_review),
        stop_on_error=bool(args.stop_on_error),
        allow_unknown_review=bool(args.allow_unknown_review),
        retry_poll_failed=bool(args.retry_poll_failed),
        verbose=bool(args.verbose),
        state_out=Path(args.state_out),
        summary_out=Path(args.summary_out),
        results_dir=Path(args.results_dir),
        reports_dir=Path(args.reports_dir),
    )
    state = run_template_lab_auto_loop(config, batch_cycle_runner=run_template_lab_batch_cycle)
    if not args.verbose:
        print(f"Template Lab auto loop stopped: {state.get('stopped_reason')}")
        print(f"Current chunk: {state.get('current_chunk')}")
        print(f"Cycles run: {state.get('cycles_run')}")
        print("Submit Alpha: disabled")
        print("DB written: false")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
