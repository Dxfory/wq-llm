"""Safe Template Lab submit/poll/bridge batch orchestrator.

This sidecar wraps the P5G stateful runner and result bridge so one chunk can be
planned, submitted, polled, and bridged without pasting several long commands.
It does not call Submit Alpha, write databases, import GUI code, or touch
credentials.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = ROOT / "generation_two" / "tools"
CORE_DIR = ROOT / "generation_two" / "core"
for module_path in (str(TOOLS_DIR), str(CORE_DIR)):
    if module_path not in sys.path:
        sys.path.insert(0, module_path)

from build_template_lab_result_bridge import build_template_lab_result_bridge_outputs  # noqa: E402
from run_template_lab_simulation_stateful import (  # noqa: E402
    render_markdown_summary,
    render_state_summary,
    run_template_lab_simulation_stateful,
    write_jsonl,
    write_text,
)
from template_lab_simulation_state import write_simulation_state  # noqa: E402
from template_lab_runtime_safety import (  # noqa: E402
    DEFAULT_RUNTIME_MODE_PATH,
    RuntimeSafetyError,
    assert_poll_allowed,
    assert_submit_allowed,
    assert_worldquant_api_allowed,
    build_safety_status,
)


DEFAULT_POLICY = ROOT / "generation_two" / "memory" / "template_lab_controlled_simulation_policy.json"
DEFAULT_EXISTING_GLOB = str(ROOT / "generation_two" / "memory" / "template_lab_simulation_results" / "template_lab_*.jsonl")
DEFAULT_RESULTS_DIR = ROOT / "generation_two" / "memory" / "template_lab_simulation_results"
DEFAULT_REPORTS_DIR = ROOT / "generation_two" / "reports"
DEFAULT_STATE_OUT = ROOT / "generation_two" / "memory" / "template_lab_simulation_state.jsonl"
DEFAULT_STATE_SUMMARY = ROOT / "generation_two" / "reports" / "template_lab_simulation_state_summary.md"
DEFAULT_TRUSTED_RESULT_INDEX = ROOT / "generation_two" / "memory" / "template_lab_trusted_result_index.json"
DEFAULT_COLLISION_QUARANTINE = ROOT / "generation_two" / "memory" / "template_lab_collision_quarantine.json"


def run_template_lab_batch_cycle(
    *,
    chunk_id: str,
    queue: str | Path | None = None,
    policy: str | Path = DEFAULT_POLICY,
    existing_results_glob: str = DEFAULT_EXISTING_GLOB,
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    reports_dir: str | Path = DEFAULT_REPORTS_DIR,
    max_items: int | None = 5,
    max_submit: int | None = 2,
    max_poll: int | None = 5,
    dry_run: bool = False,
    execute_submit: bool = False,
    execute_poll: bool = False,
    run_bridge: bool = False,
    allow_empty_bridge: bool = False,
    wait_seconds: int = 0,
    submit_cooldown_seconds: int = 0,
    poll_once: bool = True,
    poll_attempts: int = 1,
    poll_max_seconds: int = 30,
    long_poll: bool = False,
    submit_timeout_seconds: int | None = None,
    continue_on_submit_timeout: bool = False,
    retry_poll_failed: bool = False,
    fetch_missing_alpha_details: bool = False,
    trusted_result_index: str | Path | None = DEFAULT_TRUSTED_RESULT_INDEX,
    collision_quarantine: str | Path | None = DEFAULT_COLLISION_QUARANTINE,
    disable_provenance_existing_success_guard: bool = False,
    runtime_mode_path: str | Path = DEFAULT_RUNTIME_MODE_PATH,
    allow_live_simulation: bool = False,
    verbose: bool = False,
    stateful_runner=run_template_lab_simulation_stateful,
    bridge_runner=build_template_lab_result_bridge_outputs,
    sleeper=time.sleep,
) -> dict[str, Any]:
    chunk = _chunk_id(chunk_id)
    paths = _paths(chunk, queue=queue, results_dir=results_dir, reports_dir=reports_dir)
    mode = _mode(dry_run=dry_run, execute_submit=execute_submit, execute_poll=execute_poll, run_bridge=run_bridge)
    safety_status = build_safety_status(
        runtime_mode_path=runtime_mode_path,
        allow_live_simulation=allow_live_simulation,
    )
    effective_poll_once = bool(poll_once and not long_poll)
    effective_submit_timeout = _submit_timeout_seconds(submit_timeout_seconds)
    effective_submit_cooldown = max(0, _positive_int(submit_cooldown_seconds, 0))
    plan = {
        "chunk_id": chunk,
        "queue_path": str(paths["queue"]),
        "existing_results_glob": existing_results_glob,
        "submit_output_path": str(paths["submit_results"]),
        "poll_output_path": str(paths["poll_results"]),
        "bridge_input_path": str(paths["poll_results"]),
        "max_submit": max_submit,
        "max_poll": max_poll,
        "poll_mode": "long_poll" if long_poll else "poll_once",
        "poll_attempts_per_url": poll_attempts,
        "poll_max_seconds": poll_max_seconds,
        "submit_timeout_seconds": effective_submit_timeout,
        "submit_cooldown_seconds": effective_submit_cooldown,
        "continue_on_submit_timeout": continue_on_submit_timeout,
        "retry_poll_failed": retry_poll_failed,
        "fetch_missing_alpha_details": fetch_missing_alpha_details,
        "trusted_result_index": str(trusted_result_index) if trusted_result_index else "",
        "collision_quarantine": str(collision_quarantine) if collision_quarantine else "",
        "disable_provenance_existing_success_guard": disable_provenance_existing_success_guard,
        "runtime_mode": safety_status["mode"],
        "submit_allowed": safety_status["submit_allowed"],
        "poll_allowed": safety_status["poll_allowed"],
        "worldquant_api_allowed": safety_status["worldquant_api_allowed"],
        "submit_alpha_allowed": safety_status["submit_alpha_allowed"],
        "mode": mode,
        "submit_alpha_disabled": True,
        "database_written": False,
    }
    if verbose:
        _print_plan(plan)

    if not dry_run:
        try:
            if execute_submit:
                assert_worldquant_api_allowed(
                    runtime_mode_path=runtime_mode_path,
                    allow_live_simulation=allow_live_simulation,
                )
                assert_submit_allowed(
                    runtime_mode_path=runtime_mode_path,
                    allow_live_simulation=allow_live_simulation,
                )
            if execute_poll or fetch_missing_alpha_details:
                assert_worldquant_api_allowed(
                    runtime_mode_path=runtime_mode_path,
                    allow_live_simulation=allow_live_simulation,
                )
                assert_poll_allowed(
                    runtime_mode_path=runtime_mode_path,
                    allow_live_simulation=allow_live_simulation,
                )
        except RuntimeSafetyError as exc:
            summary = {
                **plan,
                "actions": [],
                "planned_submit_queue_ids": [],
                "planned_poll_queue_ids": [],
                "planned_fetch_missing_alpha_details_queue_ids": [],
                "planned_fetch_missing_alpha_details_alpha_ids": [],
                "skipped_existing_success_queue_ids": [],
                "trusted_result_index_loaded": False,
                "collision_quarantine_loaded": False,
                "provenance_existing_success_guard_enabled": False,
                "existing_success_candidates_considered": 0,
                "existing_success_trusted_skips": 0,
                "existing_success_untrusted_blocked_skips": 0,
                "existing_success_quarantine_blocked_skips": 0,
                "poll_candidates_queue_ids": [],
                "poll_failed_blocked_queue_ids": [],
                "skipped_limit_queue_ids": [],
                "next_eligible_submit_candidates": [],
                "blocked_candidates": [{"queue_id": "", "reason": str(exc)}],
                "remaining_unprocessed_candidates_count": 0,
                "submit_summary": None,
                "poll_summary": None,
                "bridge_skipped_reason": "p11_runtime_safety_lock",
                "bridge_empty_input_detected": False,
                "bridge_outputs_not_overwritten": False,
                "completed_successes": 0,
                "completed_missing_metrics": 0,
                "detail_fetch_attempts": 0,
                "detail_fetch_successes": 0,
                "detail_fetch_still_missing_metrics": 0,
                "skipped_resubmit_completed_alpha_rows": 0,
                "still_running": 0,
                "lifecycle_errors": 0,
                "new_submissions_in_poll": 0,
                "submit_success_queue_ids": [],
                "submit_timeout_queue_ids": [],
                "submit_hard_timeouts": 0,
                "stop_reason": "p11_runtime_safety_lock",
                "worldquant_api_called_by_orchestrator": False,
                "credentials_accessed_by_orchestrator": False,
                "submit_alpha_performed": False,
                "recommended_commands": _recommended_commands(chunk),
            }
            if verbose:
                _print_summary(summary)
            return summary

    submit_run = None
    poll_run = None
    bridge_result = None
    actions: list[str] = []
    submit_existing_glob = _combine_existing_globs(existing_results_glob, paths["submit_results"])

    if dry_run or execute_submit:
        submit_run = stateful_runner(
            queue_path=paths["queue"],
            policy_path=policy,
            existing_results_glob=submit_existing_glob,
            max_items=max_items,
            execute=execute_submit and not dry_run,
            submit_only=True,
            poll_only=False,
            max_submit=max_submit,
            submit_timeout_seconds=effective_submit_timeout,
            submit_cooldown_seconds=effective_submit_cooldown,
            continue_on_submit_timeout=continue_on_submit_timeout,
            retry_poll_failed=retry_poll_failed,
            verbose=verbose,
            checkpoint_results_path=paths["submit_results"] if execute_submit and not dry_run else None,
            checkpoint_state_path=DEFAULT_STATE_OUT if execute_submit and not dry_run else None,
            checkpoint_summary_path=paths["submit_summary"] if execute_submit and not dry_run else None,
            trusted_result_index=trusted_result_index,
            collision_quarantine=collision_quarantine,
            disable_provenance_existing_success_guard=disable_provenance_existing_success_guard,
            runtime_mode_path=runtime_mode_path,
            allow_live_simulation=allow_live_simulation,
        )
        actions.append("submit_plan" if dry_run else "submit_only")
        if not dry_run:
            _write_stateful_outputs(submit_run, paths["submit_results"], paths["submit_summary"])

    if wait_seconds and execute_submit and execute_poll and not dry_run:
        try:
            _countdown(wait_seconds, sleeper=sleeper)
        except KeyboardInterrupt:
            if submit_run is not None:
                submit_run.summary["stop_reason"] = "interrupted_during_cooldown"
                submit_run.summary["interrupted_during_cooldown"] = int(submit_run.summary.get("interrupted_during_cooldown") or 0) + 1
                submit_run.summary["submit_cooldown_seconds"] = effective_submit_cooldown
                submit_run.summary["next_recommended_command"] = _recommended_commands(chunk)["poll_only_bridge"]
                _write_stateful_outputs(submit_run, paths["submit_results"], paths["submit_summary"])
            actions.append("interrupted_during_cooldown")
            summary = {
                **plan,
                "actions": actions,
                "planned_submit_queue_ids": _summary_list(submit_run, "planned_submit_queue_ids"),
                "planned_poll_queue_ids": [],
                **_planner_report_fields(submit_run, None),
                "completed_missing_metrics": _summary_value(submit_run, "completed_missing_metrics_count"),
                "detail_fetch_attempts": _summary_value(submit_run, "detail_fetch_attempts"),
                "detail_fetch_successes": _summary_value(submit_run, "detail_fetch_successes"),
                "detail_fetch_still_missing_metrics": _summary_value(submit_run, "detail_fetch_still_missing_metrics"),
                "skipped_resubmit_completed_alpha_rows": _summary_value(submit_run, "skipped_resubmit_completed_alpha_rows"),
                "submit_summary": submit_run.summary if submit_run else None,
                "poll_summary": None,
                "bridge_skipped_reason": "interrupted_during_cooldown",
                "bridge_empty_input_detected": False,
                "bridge_outputs_not_overwritten": False,
                "poll_mode": "long_poll" if long_poll else "poll_once",
                "poll_attempts_per_url": poll_attempts,
                "poll_max_seconds": poll_max_seconds,
                "completed_successes": 0,
                "still_running": 0,
                "lifecycle_errors": 0,
                "new_submissions_in_poll": 0,
                "submit_timeout_seconds": effective_submit_timeout,
                "submit_cooldown_seconds": effective_submit_cooldown,
                "continue_on_submit_timeout": continue_on_submit_timeout,
                "submit_success_queue_ids": _summary_list(submit_run, "submit_success_queue_ids"),
                "submit_timeout_queue_ids": _summary_list(submit_run, "submit_timeout_queue_ids"),
                "submit_hard_timeouts": _summary_value(submit_run, "submit_hard_timeouts"),
                "stop_reason": "interrupted_during_cooldown",
                "worldquant_api_called_by_orchestrator": False,
                "credentials_accessed_by_orchestrator": False,
                "submit_alpha_performed": False,
                "recommended_commands": _recommended_commands(chunk),
            }
            if verbose:
                _print_summary(summary)
            return summary

    if fetch_missing_alpha_details:
        poll_existing_glob = existing_results_glob
    elif dry_run or execute_poll:
        poll_existing_glob = _combine_existing_globs(existing_results_glob, paths["submit_results"])
    else:
        poll_existing_glob = existing_results_glob

    if dry_run or execute_poll or fetch_missing_alpha_details:
        poll_run = stateful_runner(
            queue_path=paths["queue"],
            policy_path=policy,
            existing_results_glob=poll_existing_glob,
            max_items=max_items,
            execute=(execute_poll or fetch_missing_alpha_details) and not dry_run,
            submit_only=False,
            poll_only=not fetch_missing_alpha_details,
            fetch_missing_alpha_details=fetch_missing_alpha_details,
            max_poll=max_poll,
            poll_once=effective_poll_once,
            long_poll=long_poll,
            poll_attempts=poll_attempts,
            poll_max_seconds=poll_max_seconds,
            retry_poll_failed=retry_poll_failed,
            verbose=verbose,
            checkpoint_results_path=paths["poll_results"] if (execute_poll or fetch_missing_alpha_details) and not dry_run else None,
            checkpoint_state_path=DEFAULT_STATE_OUT if (execute_poll or fetch_missing_alpha_details) and not dry_run else None,
            trusted_result_index=trusted_result_index,
            collision_quarantine=collision_quarantine,
            disable_provenance_existing_success_guard=disable_provenance_existing_success_guard,
            runtime_mode_path=runtime_mode_path,
            allow_live_simulation=allow_live_simulation,
        )
        actions.append("poll_plan" if dry_run else "fetch_missing_alpha_details" if fetch_missing_alpha_details else "poll_only")
        if not dry_run:
            if fetch_missing_alpha_details and not poll_run.results:
                write_text(paths["poll_summary"], render_markdown_summary(poll_run.summary))
                write_simulation_state(DEFAULT_STATE_OUT, poll_run.state_records)
                write_text(DEFAULT_STATE_SUMMARY, render_state_summary(poll_run.state_records, poll_run.summary))
            else:
                _write_stateful_outputs(poll_run, paths["poll_results"], paths["poll_summary"])

    bridge_skipped_reason = ""
    if run_bridge:
        if dry_run:
            bridge_skipped_reason = "dry_run_no_bridge_write"
        elif not _jsonl_has_rows(paths["poll_results"]) and not allow_empty_bridge:
            bridge_skipped_reason = "poll_result_missing_or_empty"
        else:
            bridge_result = bridge_runner(
                results_glob=str(paths["poll_results"]),
                queue=paths["queue"],
                chunks_glob=str(paths["queue"]),
                out_normalized=paths["normalized"],
                out_quality_input=paths["quality_input"],
                out_quality_results=paths["quality_results"],
                out_submit_review=paths["submit_review"],
                out_rejected=paths["rejected"],
                out_timeout=paths["timeout"],
                summary_out=paths["bridge_summary"],
                quality_summary_out=paths["quality_summary"],
                out_template_feedback=paths["template_feedback"],
                out_template_scorecard=paths["template_scorecard"],
                out_template_active=paths["template_active"],
                out_template_cooldown=paths["template_cooldown"],
                out_template_retired=paths["template_retired"],
                template_feedback_summary_out=paths["feedback_summary"],
                run_quality_gate=True,
                run_template_feedback=True,
                fail_on_empty=not allow_empty_bridge,
                allow_empty_output=allow_empty_bridge,
                verbose=verbose,
            )
            actions.append("bridge")

    summary = {
        **plan,
        "actions": actions,
        "planned_submit_queue_ids": _summary_list(submit_run, "planned_submit_queue_ids"),
        "planned_poll_queue_ids": _summary_list(poll_run, "planned_poll_queue_ids"),
        **_planner_report_fields(submit_run, poll_run),
        "submit_summary": submit_run.summary if submit_run else None,
        "poll_summary": poll_run.summary if poll_run else None,
        "bridge_skipped_reason": bridge_skipped_reason,
        "bridge_empty_input_detected": bool(bridge_result and bridge_result.get("empty_input_detected")),
        "bridge_outputs_not_overwritten": bool(bridge_result and bridge_result.get("outputs_not_overwritten")),
        "poll_mode": "long_poll" if long_poll else "poll_once",
        "poll_attempts_per_url": poll_attempts,
        "poll_max_seconds": poll_max_seconds,
        "completed_successes": _summary_value(poll_run, "completed_successes"),
        "completed_missing_metrics": _deduped_or_max_count(submit_run, poll_run, "completed_missing_metrics_count", "planned_fetch_missing_alpha_details_queue_ids"),
        "detail_fetch_attempts": _deduped_or_max_count(submit_run, poll_run, "detail_fetch_attempts", "planned_fetch_missing_alpha_details_queue_ids"),
        "detail_fetch_successes": max(_summary_value(submit_run, "detail_fetch_successes"), _summary_value(poll_run, "detail_fetch_successes")),
        "detail_fetch_still_missing_metrics": max(_summary_value(submit_run, "detail_fetch_still_missing_metrics"), _summary_value(poll_run, "detail_fetch_still_missing_metrics")),
        "skipped_resubmit_completed_alpha_rows": _deduped_or_max_count(submit_run, poll_run, "skipped_resubmit_completed_alpha_rows", "planned_fetch_missing_alpha_details_queue_ids"),
        "still_running": _summary_value(poll_run, "still_running"),
        "lifecycle_errors": _summary_value(poll_run, "timeouts_with_progress_url") + _summary_value(poll_run, "failures_without_progress_url"),
        "new_submissions_in_poll": 0,
        "submit_timeout_seconds": effective_submit_timeout,
        "submit_cooldown_seconds": effective_submit_cooldown,
        "continue_on_submit_timeout": continue_on_submit_timeout,
        "submit_success_queue_ids": _summary_list(submit_run, "submit_success_queue_ids"),
        "submit_timeout_queue_ids": _summary_list(submit_run, "submit_timeout_queue_ids"),
        "submit_hard_timeouts": _summary_value(submit_run, "submit_hard_timeouts"),
        "stop_reason": _summary_text(submit_run, "stop_reason") or _summary_text(poll_run, "stop_reason"),
        "worldquant_api_called_by_orchestrator": False,
        "credentials_accessed_by_orchestrator": False,
        "submit_alpha_performed": False,
        "recommended_commands": _recommended_commands(chunk),
    }
    if verbose:
        _print_summary(summary)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run one safe Template Lab batch cycle for a chunk.")
    parser.add_argument("--chunk-id", required=True)
    parser.add_argument("--queue", default=None)
    parser.add_argument("--policy", default=str(DEFAULT_POLICY))
    parser.add_argument("--existing-results-glob", default=DEFAULT_EXISTING_GLOB)
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--reports-dir", default=str(DEFAULT_REPORTS_DIR))
    parser.add_argument("--max-items", type=int, default=5)
    parser.add_argument("--max-submit", type=int, default=2)
    parser.add_argument("--max-poll", type=int, default=5)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute-submit", action="store_true")
    parser.add_argument("--execute-poll", action="store_true")
    parser.add_argument("--run-bridge", action="store_true")
    parser.add_argument("--allow-empty-bridge", action="store_true", default=False)
    parser.add_argument("--wait-seconds", type=int, default=0)
    parser.add_argument("--submit-timeout-seconds", type=int, default=None)
    parser.add_argument("--submit-cooldown-seconds", type=int, default=0)
    parser.add_argument("--continue-on-submit-timeout", action="store_true")
    parser.add_argument("--retry-poll-failed", action="store_true")
    parser.add_argument("--fetch-missing-alpha-details", action="store_true")
    parser.add_argument("--trusted-result-index", default=str(DEFAULT_TRUSTED_RESULT_INDEX))
    parser.add_argument("--collision-quarantine", default=str(DEFAULT_COLLISION_QUARANTINE))
    parser.add_argument("--disable-provenance-existing-success-guard", action="store_true")
    parser.add_argument("--runtime-mode", default=str(DEFAULT_RUNTIME_MODE_PATH))
    parser.add_argument("--allow-live-simulation", action="store_true")
    parser.add_argument("--poll-once", action="store_true", default=True)
    parser.add_argument("--poll-attempts", type=int, default=1)
    parser.add_argument("--poll-max-seconds", type=int, default=30)
    parser.add_argument("--long-poll", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    dry_run = bool(
        args.dry_run
        or not (args.execute_submit or args.execute_poll or args.run_bridge or args.fetch_missing_alpha_details)
    )
    summary = run_template_lab_batch_cycle(
        chunk_id=args.chunk_id,
        queue=args.queue,
        policy=args.policy,
        existing_results_glob=args.existing_results_glob,
        results_dir=args.results_dir,
        reports_dir=args.reports_dir,
        max_items=args.max_items,
        max_submit=args.max_submit,
        max_poll=args.max_poll,
        dry_run=dry_run,
        execute_submit=args.execute_submit,
        execute_poll=args.execute_poll,
        run_bridge=args.run_bridge,
        allow_empty_bridge=args.allow_empty_bridge,
        wait_seconds=max(0, args.wait_seconds),
        submit_timeout_seconds=args.submit_timeout_seconds,
        submit_cooldown_seconds=args.submit_cooldown_seconds,
        continue_on_submit_timeout=bool(args.continue_on_submit_timeout),
        retry_poll_failed=bool(args.retry_poll_failed),
        fetch_missing_alpha_details=bool(args.fetch_missing_alpha_details),
        trusted_result_index=args.trusted_result_index,
        collision_quarantine=args.collision_quarantine,
        disable_provenance_existing_success_guard=bool(args.disable_provenance_existing_success_guard),
        runtime_mode_path=args.runtime_mode,
        allow_live_simulation=bool(args.allow_live_simulation),
        poll_once=bool(args.poll_once),
        poll_attempts=args.poll_attempts,
        poll_max_seconds=args.poll_max_seconds,
        long_poll=bool(args.long_poll),
        verbose=args.verbose,
    )
    if not args.verbose:
        _print_summary(summary)
    return 2 if summary.get("stop_reason") == "p11_runtime_safety_lock" else 0


def _write_stateful_outputs(run: Any, results_path: Path, summary_path: Path) -> None:
    write_jsonl(results_path, run.results)
    write_text(summary_path, render_markdown_summary(run.summary))
    write_simulation_state(DEFAULT_STATE_OUT, run.state_records)
    write_text(DEFAULT_STATE_SUMMARY, render_state_summary(run.state_records, run.summary))


def _paths(chunk: str, *, queue: str | Path | None, results_dir: str | Path, reports_dir: str | Path) -> dict[str, Path]:
    results = Path(results_dir)
    reports = Path(reports_dir)
    return {
        "queue": Path(queue) if queue else ROOT / "generation_two" / "memory" / "template_lab_smoke_chunks" / f"template_lab_smoke_chunk_{chunk}.jsonl",
        "submit_results": results / f"template_lab_submit_only_results_chunk_{chunk}_p5h.jsonl",
        "poll_results": results / f"template_lab_poll_only_results_chunk_{chunk}_p5h.jsonl",
        "submit_summary": reports / f"template_lab_submit_only_summary_chunk_{chunk}_p5h.md",
        "poll_summary": reports / f"template_lab_poll_only_summary_chunk_{chunk}_p5h.md",
        "bridge_summary": reports / f"template_lab_result_bridge_summary_chunk_{chunk}_p5h.md",
        "quality_summary": reports / f"template_lab_quality_gate_summary_chunk_{chunk}_p5h.md",
        "feedback_summary": reports / f"template_lab_template_feedback_summary_chunk_{chunk}_p5h.md",
        "normalized": results / f"template_lab_normalized_results_chunk_{chunk}_p5h.jsonl",
        "quality_input": results / f"template_lab_quality_gate_input_chunk_{chunk}_p5h.jsonl",
        "quality_results": results / f"template_lab_quality_gate_results_chunk_{chunk}_p5h.jsonl",
        "submit_review": results / f"template_lab_submit_review_pool_chunk_{chunk}_p5h.jsonl",
        "rejected": results / f"template_lab_quality_rejected_memory_chunk_{chunk}_p5h.jsonl",
        "timeout": results / f"template_lab_timeout_memory_chunk_{chunk}_p5h.jsonl",
        "template_feedback": results / f"template_lab_template_feedback_results_chunk_{chunk}_p5h.jsonl",
        "template_scorecard": results / f"template_lab_template_scorecard_chunk_{chunk}_p5h.jsonl",
        "template_active": results / f"template_lab_template_active_pool_chunk_{chunk}_p5h.jsonl",
        "template_cooldown": results / f"template_lab_template_cooldown_pool_chunk_{chunk}_p5h.jsonl",
        "template_retired": results / f"template_lab_template_retired_pool_chunk_{chunk}_p5h.jsonl",
    }


def _jsonl_has_rows(path: Path) -> bool:
    if not path.exists() or not path.is_file():
        return False
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.strip():
                try:
                    json.loads(line)
                except json.JSONDecodeError:
                    continue
                return True
    return False


def _combine_existing_globs(existing_results_glob: str, submit_results_path: Path) -> list[str]:
    values: list[str] = []
    if existing_results_glob:
        values.append(str(existing_results_glob))
    values.append(str(submit_results_path))
    values.append(str(DEFAULT_STATE_OUT))
    return _dedupe(values)


def _chunk_id(value: str) -> str:
    text = str(value).strip()
    return text.zfill(4) if text.isdigit() else text


def _mode(*, dry_run: bool, execute_submit: bool, execute_poll: bool, run_bridge: bool) -> str:
    if dry_run:
        return "dry_run"
    parts = []
    if execute_submit:
        parts.append("execute_submit")
    if execute_poll:
        parts.append("execute_poll")
    if run_bridge:
        parts.append("bridge")
    return "+".join(parts) if parts else "plan_only"


def _summary_list(run: Any, key: str) -> list[str]:
    if run is None:
        return []
    values = run.summary.get(key) if isinstance(run.summary, Mapping) else []
    return list(values) if isinstance(values, list) else []


def _summary_value(run: Any, key: str) -> int:
    if run is None or not isinstance(run.summary, Mapping):
        return 0
    try:
        return int(run.summary.get(key) or 0)
    except (TypeError, ValueError):
        return 0


def _summary_text(run: Any, key: str) -> str:
    if run is None or not isinstance(run.summary, Mapping):
        return ""
    value = run.summary.get(key)
    return str(value).strip() if value not in (None, "") else ""


def _summary_items(run: Any, key: str) -> list[dict[str, Any]]:
    if run is None or not isinstance(run.summary, Mapping):
        return []
    values = run.summary.get(key)
    return [dict(item) for item in values if isinstance(item, Mapping)] if isinstance(values, list) else []


def _deduped_or_max_count(submit_run: Any, poll_run: Any, count_key: str, list_key: str) -> int:
    deduped = _dedupe(_summary_list(submit_run, list_key) + _summary_list(poll_run, list_key))
    if deduped:
        return len(deduped)
    return max(_summary_value(submit_run, count_key), _summary_value(poll_run, count_key))


def _planner_report_fields(submit_run: Any, poll_run: Any) -> dict[str, Any]:
    blocked = _dedupe_blocked(_summary_items(submit_run, "blocked_candidates") + _summary_items(poll_run, "blocked_candidates"))
    remaining_values = [
        _summary_value(run, "remaining_unprocessed_candidates_count")
        for run in (submit_run, poll_run)
        if run is not None
    ]
    remaining = min(remaining_values) if remaining_values else 0
    return {
        "skipped_existing_success_queue_ids": _dedupe(_summary_list(submit_run, "skipped_existing_success_queue_ids") + _summary_list(poll_run, "skipped_existing_success_queue_ids")),
        "trusted_result_index_loaded": bool(_summary_value(submit_run, "trusted_result_index_loaded") or _summary_value(poll_run, "trusted_result_index_loaded")),
        "collision_quarantine_loaded": bool(_summary_value(submit_run, "collision_quarantine_loaded") or _summary_value(poll_run, "collision_quarantine_loaded")),
        "provenance_existing_success_guard_enabled": bool(_summary_value(submit_run, "provenance_existing_success_guard_enabled") or _summary_value(poll_run, "provenance_existing_success_guard_enabled")),
        "existing_success_candidates_considered": _summary_value(submit_run, "existing_success_candidates_considered") + _summary_value(poll_run, "existing_success_candidates_considered"),
        "existing_success_trusted_skips": _summary_value(submit_run, "existing_success_trusted_skips") + _summary_value(poll_run, "existing_success_trusted_skips"),
        "existing_success_untrusted_blocked_skips": _summary_value(submit_run, "existing_success_untrusted_blocked_skips") + _summary_value(poll_run, "existing_success_untrusted_blocked_skips"),
        "existing_success_quarantine_blocked_skips": _summary_value(submit_run, "existing_success_quarantine_blocked_skips") + _summary_value(poll_run, "existing_success_quarantine_blocked_skips"),
        "poll_candidates_queue_ids": _summary_list(poll_run, "poll_candidates_queue_ids"),
        "poll_failed_blocked_queue_ids": _dedupe(_summary_list(submit_run, "poll_failed_blocked_queue_ids") + _summary_list(poll_run, "poll_failed_blocked_queue_ids")),
        "skipped_limit_queue_ids": _dedupe(_summary_list(submit_run, "skipped_limit_queue_ids") + _summary_list(poll_run, "skipped_limit_queue_ids")),
        "planned_fetch_missing_alpha_details_queue_ids": _dedupe(_summary_list(submit_run, "planned_fetch_missing_alpha_details_queue_ids") + _summary_list(poll_run, "planned_fetch_missing_alpha_details_queue_ids")),
        "planned_fetch_missing_alpha_details_alpha_ids": _dedupe(_summary_list(submit_run, "planned_fetch_missing_alpha_details_alpha_ids") + _summary_list(poll_run, "planned_fetch_missing_alpha_details_alpha_ids")),
        "next_eligible_submit_candidates": _summary_list(submit_run, "next_eligible_submit_candidates"),
        "blocked_candidates": blocked,
        "remaining_unprocessed_candidates_count": remaining,
    }


def _dedupe(values: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        text = str(value)
        if text and text not in seen:
            seen.add(text)
            out.append(text)
    return out


def _dedupe_blocked(values: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str]] = set()
    out: list[dict[str, Any]] = []
    for item in values:
        queue_id = str(item.get("queue_id") or "")
        reason = str(item.get("reason") or "")
        key = (queue_id, reason)
        if key not in seen:
            seen.add(key)
            out.append(dict(item))
    return out


def _submit_timeout_seconds(value: int | None = None) -> int:
    if value is not None:
        try:
            return max(1, int(value))
        except (TypeError, ValueError):
            return 60
    try:
        return max(1, int(os.environ.get("WQ_HTTP_TIMEOUT_SECONDS") or 60))
    except (TypeError, ValueError):
        return 60


def _positive_int(value: Any, default: int) -> int:
    try:
        parsed = int(value)
        return parsed if parsed >= 0 else default
    except (TypeError, ValueError):
        return default


def _countdown(seconds: int, *, sleeper) -> None:
    for remaining in range(seconds, 0, -1):
        print(f"[template-lab-batch] waiting {remaining}s before poll", flush=True)
        sleeper(1)


def _print_plan(plan: Mapping[str, Any]) -> None:
    print("[template-lab-batch] Execution plan", flush=True)
    for key in (
        "chunk_id",
        "queue_path",
        "existing_results_glob",
        "submit_output_path",
        "poll_output_path",
        "bridge_input_path",
        "max_submit",
        "max_poll",
        "poll_mode",
        "poll_attempts_per_url",
        "poll_max_seconds",
        "submit_timeout_seconds",
        "submit_cooldown_seconds",
        "continue_on_submit_timeout",
        "retry_poll_failed",
        "trusted_result_index",
        "collision_quarantine",
        "disable_provenance_existing_success_guard",
        "runtime_mode",
        "submit_allowed",
        "poll_allowed",
        "worldquant_api_allowed",
        "submit_alpha_allowed",
        "mode",
    ):
        print(f"[template-lab-batch] {key}: {plan.get(key)}", flush=True)


def _print_summary(summary: Mapping[str, Any]) -> None:
    print(f"Chunk id: {summary.get('chunk_id')}")
    print(f"Mode: {summary.get('mode')}")
    print(f"Runtime mode: {summary.get('runtime_mode')}")
    print(f"Submit allowed: {summary.get('submit_allowed')}")
    print(f"Poll allowed: {summary.get('poll_allowed')}")
    print(f"WorldQuant API allowed: {summary.get('worldquant_api_allowed')}")
    print(f"Submit Alpha allowed: {summary.get('submit_alpha_allowed')}")
    print(f"Queue path: {summary.get('queue_path')}")
    print(f"Submit output path: {summary.get('submit_output_path')}")
    print(f"Poll output path: {summary.get('poll_output_path')}")
    print(f"Planned submit queue_ids: {summary.get('planned_submit_queue_ids')}")
    print(f"Planned poll queue_ids: {summary.get('planned_poll_queue_ids')}")
    print(f"Planned fetch-missing-alpha-details queue_ids: {summary.get('planned_fetch_missing_alpha_details_queue_ids')}")
    print(f"Planned fetch-missing-alpha-details alpha_ids: {summary.get('planned_fetch_missing_alpha_details_alpha_ids')}")
    print(f"Skipped existing success queue_ids: {summary.get('skipped_existing_success_queue_ids')}")
    print(f"Trusted result index loaded: {summary.get('trusted_result_index_loaded')}")
    print(f"Collision quarantine loaded: {summary.get('collision_quarantine_loaded')}")
    print(f"Provenance existing success guard enabled: {summary.get('provenance_existing_success_guard_enabled')}")
    print(f"Existing success candidates considered: {summary.get('existing_success_candidates_considered')}")
    print(f"Existing success trusted skips: {summary.get('existing_success_trusted_skips')}")
    print(f"Existing success untrusted blocked skips: {summary.get('existing_success_untrusted_blocked_skips')}")
    print(f"Existing success quarantine blocked skips: {summary.get('existing_success_quarantine_blocked_skips')}")
    print(f"Poll candidate queue_ids: {summary.get('poll_candidates_queue_ids')}")
    print(f"Poll-failed blocked queue_ids: {summary.get('poll_failed_blocked_queue_ids')}")
    print(f"Skipped-limit queue_ids: {summary.get('skipped_limit_queue_ids')}")
    print(f"Next eligible submit candidates: {summary.get('next_eligible_submit_candidates')}")
    print(f"Blocked candidates and reasons: {summary.get('blocked_candidates')}")
    print(f"Remaining unprocessed candidates: {summary.get('remaining_unprocessed_candidates_count')}")
    print(f"Poll mode: {summary.get('poll_mode')}")
    print(f"Poll attempts per URL: {summary.get('poll_attempts_per_url')}")
    print(f"Per-row submit hard timeout seconds: {summary.get('submit_timeout_seconds')}")
    print(f"Submit cooldown seconds: {summary.get('submit_cooldown_seconds')}")
    print(f"Continue on submit timeout: {summary.get('continue_on_submit_timeout')}")
    print(f"Submit success queue_ids: {summary.get('submit_success_queue_ids')}")
    print(f"Submit timeout queue_ids: {summary.get('submit_timeout_queue_ids')}")
    print(f"Submit hard timeouts: {summary.get('submit_hard_timeouts')}")
    print(f"Completed successes: {summary.get('completed_successes')}")
    print(f"Completed missing metrics: {summary.get('completed_missing_metrics')}")
    print(f"Detail fetch attempts: {summary.get('detail_fetch_attempts')}")
    print(f"Detail fetch successes: {summary.get('detail_fetch_successes')}")
    print(f"Detail fetch still missing metrics: {summary.get('detail_fetch_still_missing_metrics')}")
    print(f"Skipped resubmit completed alpha rows: {summary.get('skipped_resubmit_completed_alpha_rows')}")
    print(f"Still running: {summary.get('still_running')}")
    print(f"Lifecycle errors: {summary.get('lifecycle_errors')}")
    poll_summary = summary.get("poll_summary") if isinstance(summary.get("poll_summary"), Mapping) else {}
    print(f"Alpha details fetched: {poll_summary.get('alpha_details_fetched_count', 0)}")
    print(f"Alpha details missing: {poll_summary.get('alpha_details_missing_count', 0)}")
    print(f"Completed missing metrics: {poll_summary.get('completed_missing_metrics_count', 0)}")
    print(f"Fetch missing alpha details candidates: {poll_summary.get('fetch_missing_alpha_details_candidates', [])}")
    print("New submissions in poll: 0")
    if summary.get("bridge_skipped_reason"):
        print(f"Bridge skipped: {summary.get('bridge_skipped_reason')}")
    print("WorldQuant API calls by orchestrator: none")
    print("Credentials accessed by orchestrator: none")
    print("DB written: false")
    print("Submit Alpha: disabled")


def _recommended_commands(chunk: str) -> dict[str, str]:
    return {
        "dry_run": f"python generation_two\\tools\\run_template_lab_batch_cycle.py --chunk-id {chunk} --dry-run --verbose",
        "submit_only": f"python generation_two\\tools\\run_template_lab_batch_cycle.py --chunk-id {chunk} --execute-submit --max-submit 2 --submit-timeout-seconds 60 --submit-cooldown-seconds 0 --verbose",
        "poll_only_bridge": f"python generation_two\\tools\\run_template_lab_batch_cycle.py --chunk-id {chunk} --execute-poll --run-bridge --max-poll 5 --poll-attempts 1 --verbose",
        "manual_cycle_submit": f"python generation_two\\tools\\run_template_lab_batch_cycle.py --chunk-id {chunk} --execute-submit --max-submit 2 --submit-timeout-seconds 60 --submit-cooldown-seconds 0 --verbose",
        "manual_cycle_poll": f"python generation_two\\tools\\run_template_lab_batch_cycle.py --chunk-id {chunk} --execute-poll --run-bridge --max-poll 5 --poll-attempts 1 --verbose",
        "retry_poll_failed": f"python generation_two\\tools\\run_template_lab_batch_cycle.py --chunk-id {chunk} --execute-poll --max-poll 1 --poll-attempts 1 --retry-poll-failed --verbose",
        "fetch_missing_alpha_details": f"python generation_two\\tools\\run_template_lab_batch_cycle.py --chunk-id {chunk} --fetch-missing-alpha-details --max-poll 5 --verbose",
    }


if __name__ == "__main__":
    raise SystemExit(main())
