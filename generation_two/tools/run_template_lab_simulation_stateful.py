"""Stateful Template Lab smoke simulation sidecar.

This wrapper adds resume and skip-existing behavior around Template Lab queue
rows. It defaults to dry-run, writes only sidecar JSONL/Markdown files, and
never performs Submit Alpha.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import types
from typing import Any, Callable, Mapping, Optional, Sequence


ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "generation_two" / "core"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from template_lab_simulation_state import (  # noqa: E402
    STATE_COMPLETED_MISSING_METRICS,
    STATE_COMPLETED_SUCCESS,
    STATE_COMPLETED_QUALITY_REJECT,
    STATE_FAILED_WITHOUT_PROGRESS_URL,
    STATE_NOT_SIMULATED,
    STATE_PENDING_RUNNING_WITH_PROGRESS_URL,
    STATE_RUNTIME_TIMEOUT_WITH_PROGRESS_URL,
    STATE_SKIPPED_MAX_BATCH,
    STATUS_INTERRUPTED_BEFORE_PROGRESS_URL,
    STATUS_INTERRUPTED_WITH_PROGRESS_URL,
    STATUS_PENDING_RUNNING_WITH_PROGRESS_URL,
    STATUS_POLL_LATER_FAILED,
    STATUS_POLL_LATER_PENDING,
    STATUS_POLL_LATER_RUNNING,
    STATUS_POLL_ONCE_INCOMPLETE,
    STATUS_POLL_ONCE_PENDING,
    STATUS_POLL_ONCE_RUNNING,
    STATUS_API_SUBMIT_HARD_TIMEOUT,
    STATUS_STILL_RUNNING_WITH_PROGRESS_URL,
    STATUS_SUBMIT_ONLY_CHECKPOINTED,
    STATUS_SUBMIT_FAILED_WITHOUT_PROGRESS_URL,
    STATUS_SUBMIT_TIMEOUT_WITHOUT_PROGRESS_URL,
    STATUS_SUBMITTED_PENDING_MONITOR,
    SimulationStateRecord,
    build_simulation_state_index,
    classify_existing_state,
    find_state_record,
    is_poll_failed_lifecycle_record,
    load_existing_simulation_results,
    merge_state_records,
    should_resume_queue_row,
    should_skip_queue_row,
    state_record_from_result,
    unique_state_records,
    write_simulation_state,
)
from alpha_hashing import expression_hash as core_expression_hash, normalize_expression as core_normalize_expression  # noqa: E402
from template_lab_result_provenance import (  # noqa: E402
    expression_hash as provenance_expression_hash,
    normalize_expression as provenance_normalize_expression,
)
from template_lab_runtime_safety import (  # noqa: E402
    DEFAULT_RUNTIME_MODE_PATH,
    RuntimeSafetyError,
    assert_poll_allowed,
    assert_submit_allowed,
    assert_worldquant_api_allowed,
)


DEFAULTS = {
    "queue": ROOT / "generation_two" / "memory" / "template_lab_smoke_chunks" / "template_lab_smoke_chunk_0001.jsonl",
    "policy": ROOT / "generation_two" / "memory" / "template_lab_controlled_simulation_policy.json",
    "existing_results_glob": ROOT / "generation_two" / "memory" / "template_lab_simulation_results" / "template_lab_*.jsonl",
    "out": ROOT / "generation_two" / "memory" / "template_lab_simulation_results" / "template_lab_stateful_results_chunk_0001.jsonl",
    "summary_out": ROOT / "generation_two" / "reports" / "template_lab_stateful_simulation_summary_chunk_0001.md",
    "state_out": ROOT / "generation_two" / "memory" / "template_lab_simulation_state.jsonl",
    "state_summary_out": ROOT / "generation_two" / "reports" / "template_lab_simulation_state_summary.md",
    "trusted_result_index": ROOT / "generation_two" / "memory" / "template_lab_trusted_result_index.json",
    "collision_quarantine": ROOT / "generation_two" / "memory" / "template_lab_collision_quarantine.json",
}

DEFAULT_QUEUE_SETTINGS = {
    "language": "Fast Expression",
    "instrument_type": "Equity",
    "region": "USA",
    "universe": "TOP3000",
    "delay": 1,
    "neutralization": "SECTOR",
    "decay": 0,
    "pasteurization": "On",
    "truncation": 0.08,
}

INVALID_FAILURE_MARKERS = (
    "fastexpr",
    "fast expression",
    "invalid expression",
    "invalid operator",
    "unknown operator",
    "unknown variable",
    "attempted to use unknown variable",
    "attempted to use inaccessible",
    "inaccessible field",
    "invalid field",
    "malformed",
    "syntax",
)

PLATFORM_FAILURE_MARKERS = (
    "429",
    "api",
    "http",
    "rate limit",
    "too many requests",
    "concurrent_simulation_limit_exceeded",
    "service unavailable",
    "temporarily unavailable",
    "timeout",
    "connection",
    "network",
    "platform",
)


@dataclass(frozen=True)
class ControlledSimulationSettings:
    region: str = "USA"
    universe: str = "TOP3000"
    instrumentType: str = "EQUITY"
    delay: int = 1
    decay: int = 0
    neutralization: str = "SECTOR"
    truncation: float = 0.08
    pasteurization: str = "ON"
    unitHandling: str = "VERIFY"
    nanHandling: str = "OFF"
    maxTrade: str = "OFF"
    language: str = "FASTEXPR"
    visualization: bool = False
    testPeriod: str = "P5Y0M0D"


@dataclass(frozen=True)
class ControlledRegionConfig:
    region: str
    universe: str
    delay: int = 1
    neutralization: str = "SECTOR"


@dataclass(frozen=True)
class StatefulSimulationRun:
    results: list[dict[str, Any]]
    state_records: list[SimulationStateRecord]
    summary: dict[str, Any]


def run_template_lab_simulation_stateful(
    *,
    queue_path: str | Path,
    policy_path: str | Path,
    existing_results_glob: str | Path | Sequence[str | Path] | None = None,
    max_items: int | None = None,
    execute: bool = False,
    skip_existing_success: bool = True,
    resume_existing: bool = True,
    retry_timeout: bool = False,
    retry_failed: bool = False,
    retry_poll_failed: bool = False,
    fetch_missing_alpha_details: bool = False,
    submit_only: bool = False,
    poll_only: bool = False,
    sync_monitor: bool = False,
    poll_once: bool = False,
    long_poll: bool = False,
    poll_attempts: int = 1,
    poll_max_seconds: int = 30,
    poll_sleep_seconds: int = 5,
    submit_timeout_seconds: int | None = None,
    submit_cooldown_seconds: int = 0,
    continue_on_submit_timeout: bool = False,
    max_submit: int | None = None,
    max_poll: int | None = None,
    verbose: bool = False,
    simulator_factory: Callable[[], Any] | None = None,
    isolated_submit_runner: Callable[..., dict[str, Any]] | None = None,
    submit_isolation: bool = True,
    now_utc: str | None = None,
    sleeper: Callable[[float], None] = time.sleep,
    checkpoint_results_path: str | Path | None = None,
    checkpoint_state_path: str | Path | None = None,
    checkpoint_summary_path: str | Path | None = None,
    trusted_result_index: str | Path | None = DEFAULTS["trusted_result_index"],
    collision_quarantine: str | Path | None = DEFAULTS["collision_quarantine"],
    disable_provenance_existing_success_guard: bool = False,
    runtime_mode_path: str | Path = DEFAULT_RUNTIME_MODE_PATH,
    allow_live_simulation: bool = False,
) -> StatefulSimulationRun:
    generated_at = now_utc or _utc_now()
    queue_rows, queue_status = safe_read_jsonl(queue_path)
    policy, policy_status = safe_read_json(policy_path)
    policy_payload = policy if isinstance(policy, dict) else {}
    existing_rows = load_existing_simulation_results(existing_results_glob, loaded_at_utc=generated_at)
    provenance_guard = _load_existing_success_guard(
        trusted_result_index=trusted_result_index,
        collision_quarantine=collision_quarantine,
        disabled=disable_provenance_existing_success_guard,
    )
    existing_state = [state_record_from_result(row, seen_at_utc=generated_at) for row in existing_rows]
    state_index = build_simulation_state_index(existing_state, seen_at_utc=generated_at)
    duplicate_queue_ids = _duplicate_queue_ids(queue_rows)

    dry_run = not execute
    try:
        if execute:
            assert_worldquant_api_allowed(
                runtime_mode_path=runtime_mode_path,
                allow_live_simulation=allow_live_simulation,
            )
            if submit_only or (not poll_only and not fetch_missing_alpha_details):
                assert_submit_allowed(
                    runtime_mode_path=runtime_mode_path,
                    allow_live_simulation=allow_live_simulation,
                )
            if poll_only or fetch_missing_alpha_details or sync_monitor or (not submit_only and not poll_only):
                assert_poll_allowed(
                    runtime_mode_path=runtime_mode_path,
                    allow_live_simulation=allow_live_simulation,
                )
    except RuntimeSafetyError as exc:
        counters: Counter[str] = Counter()
        blocked_reasons = Counter({"p11_runtime_safety_lock": 1})
        summary = _summary(
            generated_at=generated_at,
            mode="blocked_by_p11_runtime_safety_lock",
            queue_status=queue_status,
            policy_status=policy_status,
            input_queue_rows=len(queue_rows),
            considered_queue_rows=0,
            existing_result_rows=len(existing_rows),
            counters=counters,
            blocked_reasons=blocked_reasons,
            duplicate_queue_ids=duplicate_queue_ids,
            planned_submit_queue_ids=[],
            planned_poll_queue_ids=[],
            poll_mode="poll_once" if poll_once else "long_poll",
            poll_attempts_per_url=poll_attempts,
            poll_max_seconds=poll_max_seconds,
            poll_sleep_seconds=poll_sleep_seconds,
            submit_timeout_seconds=submit_timeout_seconds,
            submit_cooldown_seconds=submit_cooldown_seconds,
            continue_on_submit_timeout=continue_on_submit_timeout,
            blocked_candidates=[{"queue_id": "", "reason": str(exc)}],
            stop_reason="p11_runtime_safety_lock",
            provenance_guard=provenance_guard,
        )
        return StatefulSimulationRun(results=[], state_records=unique_state_records(existing_state), summary=summary)
    effective_max_submit = _limit_or_fallback(max_submit, max_items)
    effective_max_poll = _limit_or_fallback(max_poll, max_items)
    effective_poll_once = bool(poll_only and (poll_once or not long_poll))
    effective_submit_timeout = _submit_timeout_seconds(submit_timeout_seconds)
    effective_submit_cooldown = max(0, _positive_int(submit_cooldown_seconds, 0))
    use_isolated_submit = bool(
        submit_only
        and submit_isolation
        and not poll_only
        and (isolated_submit_runner is not None or simulator_factory is None)
    )
    mode = _execution_mode(
        dry_run=dry_run,
        submit_only=submit_only,
        poll_only=poll_only,
        sync_monitor=sync_monitor,
        poll_once=effective_poll_once,
        long_poll=long_poll,
        fetch_missing_alpha_details=fetch_missing_alpha_details,
    )
    counters: Counter[str] = Counter()
    blocked_reasons: Counter[str] = Counter()
    results: list[dict[str, Any]] = []
    state_outputs: list[SimulationStateRecord] = list(existing_state)
    selected_rows = _limit_queue_rows(queue_rows, max_items)

    safety_refusals = validate_policy(policy_payload, policy_status)
    if execute and safety_refusals:
        summary = _summary(
            generated_at=generated_at,
            mode=mode,
            queue_status=queue_status,
            policy_status=policy_status,
            input_queue_rows=len(queue_rows),
            considered_queue_rows=len(selected_rows),
            existing_result_rows=len(existing_rows),
            counters=counters,
            blocked_reasons=Counter(safety_refusals),
            duplicate_queue_ids=duplicate_queue_ids,
            planned_submit_queue_ids=[],
            planned_poll_queue_ids=[],
            poll_mode="poll_once" if effective_poll_once else "long_poll",
            poll_attempts_per_url=poll_attempts,
            poll_max_seconds=poll_max_seconds,
            poll_sleep_seconds=poll_sleep_seconds,
            submit_timeout_seconds=effective_submit_timeout,
            submit_cooldown_seconds=effective_submit_cooldown,
            continue_on_submit_timeout=continue_on_submit_timeout,
            fetch_missing_alpha_details_alpha_ids=[],
            blocked_candidates=[{"queue_id": "", "reason": reason} for reason in safety_refusals],
            stop_reason="execution_refused_by_policy",
            provenance_guard=provenance_guard,
        )
        return StatefulSimulationRun(results=[], state_records=unique_state_records(state_outputs), summary=summary)

    submit_plan: list[tuple[dict[str, Any], dict[str, Any]]] = []
    poll_plan: list[tuple[dict[str, Any], SimulationStateRecord, dict[str, Any]]] = []
    planned_submit_queue_ids: list[str] = []
    planned_poll_queue_ids: list[str] = []
    submit_success_queue_ids: list[str] = []
    submit_timeout_queue_ids: list[str] = []
    skipped_existing_success_queue_ids: list[str] = []
    poll_failed_blocked_queue_ids: list[str] = []
    skipped_limit_queue_ids: list[str] = []
    fetch_missing_alpha_details_queue_ids: list[str] = []
    fetch_missing_alpha_details_alpha_ids: list[str] = []
    blocked_candidates: list[dict[str, str]] = []
    seen_queue_ids: set[str] = set()

    if fetch_missing_alpha_details:
        return _run_fetch_missing_alpha_details_mode(
            selected_rows=selected_rows,
            queue_rows=queue_rows,
            queue_status=queue_status,
            policy_status=policy_status,
            existing_rows=existing_rows,
            existing_state=existing_state,
            duplicate_queue_ids=duplicate_queue_ids,
            generated_at=generated_at,
            mode=mode,
            dry_run=dry_run,
            simulator_factory=simulator_factory,
            verbose=verbose,
            max_items=max_items,
            max_poll=effective_max_poll,
            poll_mode="poll_once" if effective_poll_once else "long_poll",
            poll_attempts=poll_attempts,
            poll_max_seconds=poll_max_seconds,
            poll_sleep_seconds=poll_sleep_seconds,
            submit_timeout_seconds=effective_submit_timeout,
            submit_cooldown_seconds=effective_submit_cooldown,
            continue_on_submit_timeout=continue_on_submit_timeout,
            checkpoint_results_path=checkpoint_results_path,
            checkpoint_state_path=checkpoint_state_path,
            checkpoint_summary_path=checkpoint_summary_path,
        )

    for row_index, row in enumerate(selected_rows, start=1):
        queue_id = _text(row.get("queue_id"))
        base = _base_result(row)
        if queue_id and queue_id in seen_queue_ids:
            counters["skipped"] += 1
            counters["duplicate_queue_ids_detected"] += 1
            blocked_reasons["duplicate_queue_id_in_queue"] += 1
            blocked_candidates.append({"queue_id": queue_id, "reason": "duplicate_queue_id_in_queue"})
            result = {
                **base,
                "simulation_status": "skipped_duplicate_queue_id",
                "error_message": "duplicate_queue_id_in_queue",
                "raw_result_summary": {"source_line_number": row.get("_source_line", row_index)},
            }
            results.append(result)
            state_outputs.append(_state_with_decision(row, STATE_NOT_SIMULATED, generated_at, reason="duplicate_queue_id_in_queue"))
            continue
        if queue_id:
            seen_queue_ids.add(queue_id)

        safety_reasons = validate_queue_row(row)
        if safety_reasons:
            counters["skipped"] += 1
            for reason in safety_reasons:
                blocked_reasons[reason] += 1
            blocked_candidates.append({"queue_id": queue_id, "reason": "; ".join(safety_reasons)})
            result = {
                **base,
                "simulation_status": "skipped_safety_block",
                "error_message": "; ".join(safety_reasons),
                "raw_result_summary": {"blocked_reasons": safety_reasons},
            }
            results.append(result)
            state_outputs.append(state_record_from_result(result, seen_at_utc=generated_at))
            continue

        existing = find_state_record(row, state_index)
        if existing and _is_invalid_failure(existing) and not retry_failed:
            if verbose:
                _console(f"Skipping existing invalid failure queue_id={queue_id}")
            counters["skipped"] += 1
            counters["skipped_failed_invalid_expression"] += 1
            blocked_candidates.append({"queue_id": queue_id, "reason": "invalid_expression_without_retry_permission"})
            result = _existing_failure_skip_result(base, existing)
            results.append(result)
            state_outputs.append(merge_state_records(existing, state_record_from_result(result, seen_at_utc=generated_at)))
            continue

        if existing and existing.state_classification == STATE_COMPLETED_MISSING_METRICS and existing.alpha_id:
            if verbose:
                _console(f"Planning alpha-detail fetch queue_id={queue_id} alpha_id={existing.alpha_id}; completed alpha is protected from resubmit")
            counters["skipped"] += 1
            counters["completed_missing_metrics"] += 1
            counters["skipped_resubmit_completed_alpha_rows"] += 1
            counters["fetch_missing_alpha_details_candidates"] += 1
            fetch_missing_alpha_details_queue_ids.append(queue_id)
            fetch_missing_alpha_details_alpha_ids.append(existing.alpha_id)
            result = _detail_fetch_planned_result(base, existing)
            results.append(result)
            state_outputs.append(merge_state_records(existing, state_record_from_result(result, seen_at_utc=generated_at)))
            continue

        if existing and should_skip_queue_row(row, state_index, skip_existing_success=skip_existing_success, retry_failed=retry_failed):
            guard_decision = _existing_success_guard_decision(row, existing, provenance_guard)
            counters["existing_success_candidates_considered"] += 1
            if not guard_decision["allowed"]:
                reason = _text(guard_decision.get("blocked_reason")) or "provenance_guard_untrusted"
                counters["existing_success_untrusted_blocked_skips"] += 1
                if reason in {"contaminated_queue_id", "quarantine_match"}:
                    counters["existing_success_quarantine_blocked_skips"] += 1
                blocked_reasons[reason] += 1
                blocked_candidates.append(
                    {
                        "queue_id": queue_id,
                        "reason": reason,
                        "blocked_reason": reason,
                        "expression": _text(row.get("expression") or row.get("proposed_variant_expression")),
                    }
                )
                if verbose:
                    _console(f"Blocked existing success skip queue_id={queue_id} reason={reason}")
            else:
                if verbose:
                    _console(f"Skipping existing success queue_id={queue_id} alpha_id={existing.alpha_id}")
                counters["skipped"] += 1
                counters["existing_success_trusted_skips"] += 1
                if existing.state_classification in {STATE_COMPLETED_SUCCESS, STATE_COMPLETED_QUALITY_REJECT}:
                    counters["skipped_existing_successes"] += 1
                    skipped_existing_success_queue_ids.append(queue_id)
                result = _existing_skip_result(base, existing, existing_rows=existing_rows)
                results.append(result)
                state_outputs.append(merge_state_records(existing, state_record_from_result(result, seen_at_utc=generated_at)))
                continue

        if existing and is_poll_failed_lifecycle_record(existing) and not retry_poll_failed:
            if verbose:
                _console(f"Blocking poll-failed lifecycle row queue_id={queue_id}; use --retry-poll-failed to poll again")
            counters["skipped"] += 1
            counters["poll_failed_blocked"] += 1
            blocked_reasons["poll_failed_lifecycle_retry_requires_flag"] += 1
            poll_failed_blocked_queue_ids.append(queue_id)
            blocked_candidates.append({"queue_id": queue_id, "reason": "poll_failed_lifecycle_retry_requires_flag"})
            result = _poll_failed_lifecycle_skip_result(base, existing)
            results.append(result)
            state_outputs.append(merge_state_records(existing, state_record_from_result(result, seen_at_utc=generated_at)))
            continue

        if existing and existing.state_classification == STATE_RUNTIME_TIMEOUT_WITH_PROGRESS_URL and not resume_existing and not retry_timeout:
            counters["skipped"] += 1
            counters["timeouts_with_progress_url"] += 1
            blocked_candidates.append({"queue_id": queue_id, "reason": "resume_existing_disabled"})
            result = _existing_resume_available_result(base, existing)
            results.append(result)
            state_outputs.append(existing)
            continue

        if existing and should_resume_queue_row(row, state_index, resume_existing=resume_existing, retry_poll_failed=retry_poll_failed):
            counters["existing_pending_running_progress_url_rows"] += 1
            if submit_only:
                counters["skipped"] += 1
                counters["skipped_existing_pending_running_progress_url"] += 1
                result = _existing_progress_url_skip_result(base, existing)
                results.append(result)
                state_outputs.append(existing)
                continue
            if _under_limit(len(poll_plan), effective_max_poll):
                if verbose:
                    _console(f"Resume candidate queue_id={queue_id} progress_url={existing.simulation_url}")
                counters["resume_candidates"] += 1
                poll_plan.append((row, existing, base))
                planned_poll_queue_ids.append(queue_id)
                if dry_run:
                    results.append(_dry_run_resume_result(base, existing))
            else:
                counters["skipped"] += 1
                blocked_reasons["max_poll_limit_reached"] += 1
                skipped_limit_queue_ids.append(queue_id)
                blocked_candidates.append({"queue_id": queue_id, "reason": "max_poll_limit_reached"})
                results.append(_limit_skip_result(base, "max_poll_limit_reached"))
            continue

        if poll_only:
            counters["not_simulated"] += 1
            results.append(_poll_only_no_progress_result(base, existing))
            state_outputs.append(_state_with_decision(row, STATE_NOT_SIMULATED, generated_at, reason="poll_only_no_progress_url"))
            continue

        if not _under_limit(len(submit_plan), effective_max_submit):
            counters["skipped"] += 1
            blocked_reasons["max_submit_limit_reached"] += 1
            skipped_limit_queue_ids.append(queue_id)
            blocked_candidates.append({"queue_id": queue_id, "reason": "max_submit_limit_reached"})
            results.append(_limit_skip_result(base, "max_submit_limit_reached"))
            continue

        if existing and existing.state_classification == STATE_FAILED_WITHOUT_PROGRESS_URL and not _can_retry_failure(existing, retry_failed=retry_failed):
            counters["skipped"] += 1
            blocked_reasons["failed_without_retry_permission"] += 1
            blocked_candidates.append({"queue_id": queue_id, "reason": "failed_without_retry_permission"})
            results.append(_existing_failure_skip_result(base, existing))
            continue

        submit_plan.append((row, base))
        planned_submit_queue_ids.append(queue_id)
        if dry_run:
            counters["planned"] += 1
            counters["planned_new_submissions"] += 1
            if verbose:
                _console(f"Dry-run planned new submission queue_id={queue_id}")
            results.append(_dry_run_submit_result(base, existing))

    if dry_run:
        state_outputs.extend(_planned_state_records(results, generated_at))
        summary = _summary(
            generated_at=generated_at,
            mode=mode,
            queue_status=queue_status,
            policy_status=policy_status,
            input_queue_rows=len(queue_rows),
            considered_queue_rows=len(selected_rows),
            existing_result_rows=len(existing_rows),
            counters=counters,
            blocked_reasons=blocked_reasons,
            duplicate_queue_ids=duplicate_queue_ids,
            planned_submit_queue_ids=planned_submit_queue_ids,
            planned_poll_queue_ids=planned_poll_queue_ids,
            poll_mode="poll_once" if effective_poll_once else "long_poll",
            poll_attempts_per_url=poll_attempts,
            poll_max_seconds=poll_max_seconds,
            poll_sleep_seconds=poll_sleep_seconds,
            submit_timeout_seconds=effective_submit_timeout,
            submit_cooldown_seconds=effective_submit_cooldown,
            continue_on_submit_timeout=continue_on_submit_timeout,
            skipped_existing_success_queue_ids=skipped_existing_success_queue_ids,
            poll_failed_blocked_queue_ids=poll_failed_blocked_queue_ids,
            skipped_limit_queue_ids=skipped_limit_queue_ids,
            fetch_missing_alpha_details_queue_ids=fetch_missing_alpha_details_queue_ids,
            fetch_missing_alpha_details_alpha_ids=fetch_missing_alpha_details_alpha_ids,
            blocked_candidates=blocked_candidates,
            stop_reason="",
            provenance_guard=provenance_guard,
        )
        return StatefulSimulationRun(results=results, state_records=unique_state_records(state_outputs), summary=summary)

    if not submit_plan and not poll_plan:
        summary = _summary(
            generated_at=generated_at,
            mode=mode,
            queue_status=queue_status,
            policy_status=policy_status,
            input_queue_rows=len(queue_rows),
            considered_queue_rows=len(selected_rows),
            existing_result_rows=len(existing_rows),
            counters=counters,
            blocked_reasons=blocked_reasons,
            duplicate_queue_ids=duplicate_queue_ids,
            planned_submit_queue_ids=planned_submit_queue_ids,
            planned_poll_queue_ids=planned_poll_queue_ids,
            poll_mode="poll_once" if effective_poll_once else "long_poll",
            poll_attempts_per_url=poll_attempts,
            poll_max_seconds=poll_max_seconds,
            poll_sleep_seconds=poll_sleep_seconds,
            submit_timeout_seconds=effective_submit_timeout,
            submit_cooldown_seconds=effective_submit_cooldown,
            continue_on_submit_timeout=continue_on_submit_timeout,
            skipped_existing_success_queue_ids=skipped_existing_success_queue_ids,
            poll_failed_blocked_queue_ids=poll_failed_blocked_queue_ids,
            skipped_limit_queue_ids=skipped_limit_queue_ids,
            fetch_missing_alpha_details_queue_ids=fetch_missing_alpha_details_queue_ids,
            fetch_missing_alpha_details_alpha_ids=fetch_missing_alpha_details_alpha_ids,
            blocked_candidates=blocked_candidates,
            stop_reason="no_runtime_work_after_state_filtering",
            provenance_guard=provenance_guard,
        )
        return StatefulSimulationRun(results=results, state_records=unique_state_records(state_outputs), summary=summary)

    simulator = None
    needs_parent_simulator = bool(poll_plan or not use_isolated_submit)
    try:
        if needs_parent_simulator:
            if verbose:
                _console("Initializing Template Lab stateful simulation client.")
            simulator = (simulator_factory or _default_simulator_factory)()
    except Exception as exc:
        for row, base in submit_plan:
            counters["failed"] += 1
            result = {
                **base,
                "simulation_status": "simulation_failed",
                "error_message": f"simulator_initialization_failed: {exc}",
                "raw_result_summary": {"exception_type": type(exc).__name__},
            }
            results.append(result)
            state_outputs.append(state_record_from_result(result, seen_at_utc=generated_at))
        for row, existing, base in poll_plan:
            counters["failed"] += 1
            result = {
                **base,
                "simulation_status": "simulation_failed",
                "simulation_url": existing.simulation_url,
                "error_message": f"simulator_initialization_failed: {exc}",
                "raw_result_summary": {"exception_type": type(exc).__name__},
            }
            results.append(result)
            state_outputs.append(merge_state_records(existing, state_record_from_result(result, seen_at_utc=generated_at)))
        summary = _summary(
            generated_at=generated_at,
            mode=mode,
            queue_status=queue_status,
            policy_status=policy_status,
            input_queue_rows=len(queue_rows),
            considered_queue_rows=len(selected_rows),
            existing_result_rows=len(existing_rows),
            counters=counters,
            blocked_reasons=blocked_reasons,
            duplicate_queue_ids=duplicate_queue_ids,
            planned_submit_queue_ids=planned_submit_queue_ids,
            planned_poll_queue_ids=planned_poll_queue_ids,
            poll_mode="poll_once" if effective_poll_once else "long_poll",
            poll_attempts_per_url=poll_attempts,
            poll_max_seconds=poll_max_seconds,
            poll_sleep_seconds=poll_sleep_seconds,
            submit_timeout_seconds=effective_submit_timeout,
            submit_cooldown_seconds=effective_submit_cooldown,
            continue_on_submit_timeout=continue_on_submit_timeout,
            skipped_existing_success_queue_ids=skipped_existing_success_queue_ids,
            poll_failed_blocked_queue_ids=poll_failed_blocked_queue_ids,
            skipped_limit_queue_ids=skipped_limit_queue_ids,
            fetch_missing_alpha_details_queue_ids=fetch_missing_alpha_details_queue_ids,
            fetch_missing_alpha_details_alpha_ids=fetch_missing_alpha_details_alpha_ids,
            blocked_candidates=blocked_candidates,
            stop_reason="simulator_initialization_failed",
            provenance_guard=provenance_guard,
        )
        return StatefulSimulationRun(results=results, state_records=unique_state_records(state_outputs), summary=summary)

    for row, existing, base in poll_plan:
        if simulator is None:
            raise RuntimeError("poll_plan requires an initialized simulator")
        counters["poll_attempts"] += 1
        result = _poll_existing(
            simulator,
            row,
            existing,
            base,
            verbose=verbose,
            poll_once=effective_poll_once,
            poll_attempts=poll_attempts,
            poll_max_seconds=poll_max_seconds,
            poll_sleep_seconds=poll_sleep_seconds,
            sleeper=sleeper,
        )
        results.append(result)
        _count_runtime_result(result, counters)
        state_outputs.append(merge_state_records(existing, state_record_from_result(result, seen_at_utc=generated_at)))

    stop_after_submit_timeout = False
    if not poll_only:
        stop_after_submit_timeout = False
        for index, (row, base) in enumerate(submit_plan):
            if index > 0 and effective_submit_cooldown:
                try:
                    sleeper(effective_submit_cooldown)
                except KeyboardInterrupt:
                    counters["interrupted_during_cooldown"] += 1
                    blocked_reasons["interrupted_during_cooldown"] += 1
                    summary = _summary(
                        generated_at=generated_at,
                        mode=mode,
                        queue_status=queue_status,
                        policy_status=policy_status,
                        input_queue_rows=len(queue_rows),
                        considered_queue_rows=len(selected_rows),
                        existing_result_rows=len(existing_rows),
                        counters=counters,
                        blocked_reasons=blocked_reasons,
                        duplicate_queue_ids=duplicate_queue_ids,
                        planned_submit_queue_ids=planned_submit_queue_ids,
                        planned_poll_queue_ids=planned_poll_queue_ids,
                        poll_mode="poll_once" if effective_poll_once else "long_poll",
                        poll_attempts_per_url=poll_attempts,
                        poll_max_seconds=poll_max_seconds,
                        poll_sleep_seconds=poll_sleep_seconds,
                        submit_timeout_seconds=effective_submit_timeout,
                        submit_cooldown_seconds=effective_submit_cooldown,
                        continue_on_submit_timeout=continue_on_submit_timeout,
                        submit_success_queue_ids=submit_success_queue_ids,
                        submit_timeout_queue_ids=submit_timeout_queue_ids,
                        skipped_existing_success_queue_ids=skipped_existing_success_queue_ids,
                        poll_failed_blocked_queue_ids=poll_failed_blocked_queue_ids,
                        skipped_limit_queue_ids=skipped_limit_queue_ids,
                        fetch_missing_alpha_details_queue_ids=fetch_missing_alpha_details_queue_ids,
                        fetch_missing_alpha_details_alpha_ids=fetch_missing_alpha_details_alpha_ids,
                        blocked_candidates=blocked_candidates,
                        stop_reason="interrupted_during_cooldown",
                        provenance_guard=provenance_guard,
                    )
                    _write_runtime_checkpoint(
                        checkpoint_results_path=checkpoint_results_path,
                        checkpoint_state_path=checkpoint_state_path,
                        checkpoint_summary_path=checkpoint_summary_path,
                        results=results,
                        state_records=state_outputs,
                        summary=summary,
                        verbose=verbose,
                    )
                    return StatefulSimulationRun(results=results, state_records=unique_state_records(state_outputs), summary=summary)
            counters["submit_attempts"] += 1
            counters["new_submissions"] += 1

            def checkpoint(checkpoint_result: Mapping[str, Any]) -> None:
                checkpoint_state = state_record_from_result(checkpoint_result, seen_at_utc=generated_at)
                if _text(checkpoint_result.get("simulation_url")):
                    counters["checkpointed_progress_url_count"] += 1
                else:
                    counters["checkpointed_submit_lifecycle_count"] += 1
                _write_runtime_checkpoint(
                    checkpoint_results_path=checkpoint_results_path,
                    checkpoint_state_path=checkpoint_state_path,
                    checkpoint_summary_path=checkpoint_summary_path,
                    results=[*results, dict(checkpoint_result)],
                    state_records=[*state_outputs, checkpoint_state],
                    summary=_summary(
                        generated_at=generated_at,
                        mode=mode,
                        queue_status=queue_status,
                        policy_status=policy_status,
                        input_queue_rows=len(queue_rows),
                        considered_queue_rows=len(selected_rows),
                        existing_result_rows=len(existing_rows),
                        counters=counters,
                        blocked_reasons=blocked_reasons,
                        duplicate_queue_ids=duplicate_queue_ids,
                        planned_submit_queue_ids=planned_submit_queue_ids,
                        planned_poll_queue_ids=planned_poll_queue_ids,
                        poll_mode="poll_once" if effective_poll_once else "long_poll",
                        poll_attempts_per_url=poll_attempts,
                        poll_max_seconds=poll_max_seconds,
                        poll_sleep_seconds=poll_sleep_seconds,
                        submit_timeout_seconds=effective_submit_timeout,
                        submit_cooldown_seconds=effective_submit_cooldown,
                        continue_on_submit_timeout=continue_on_submit_timeout,
                        submit_success_queue_ids=submit_success_queue_ids,
                        submit_timeout_queue_ids=submit_timeout_queue_ids,
                        skipped_existing_success_queue_ids=skipped_existing_success_queue_ids,
                        poll_failed_blocked_queue_ids=poll_failed_blocked_queue_ids,
                        skipped_limit_queue_ids=skipped_limit_queue_ids,
                        fetch_missing_alpha_details_queue_ids=fetch_missing_alpha_details_queue_ids,
                        fetch_missing_alpha_details_alpha_ids=fetch_missing_alpha_details_alpha_ids,
                        blocked_candidates=blocked_candidates,
                        stop_reason="interrupted_after_checkpoint",
                        provenance_guard=provenance_guard,
                    ),
                    verbose=verbose,
                )

            if use_isolated_submit:
                result = _submit_new_isolated(
                    row,
                    base,
                    submit_timeout_seconds=effective_submit_timeout,
                    submitted_at_utc=generated_at,
                    verbose=verbose,
                    isolated_submit_runner=isolated_submit_runner,
                )
                checkpoint(result)
            else:
                if simulator is None:
                    raise RuntimeError("submit_plan requires an initialized simulator when isolation is disabled")
                result = _submit_new(
                    simulator,
                    row,
                    base,
                    submit_only=submit_only,
                    verbose=verbose,
                    submitted_at_utc=generated_at,
                    checkpoint=checkpoint,
                )
            results.append(result)
            _count_submit_result(result, counters)
            _count_runtime_result(result, counters)
            state_outputs.append(state_record_from_result(result, seen_at_utc=generated_at))
            if _text(result.get("simulation_url")):
                submit_success_queue_ids.append(_text(base.get("queue_id")))
            if _is_submit_hard_timeout_result(result):
                submit_timeout_queue_ids.append(_text(base.get("queue_id")))
                blocked_reasons[STATUS_API_SUBMIT_HARD_TIMEOUT] += 1
                if not continue_on_submit_timeout:
                    stop_after_submit_timeout = True
                    break
            if _text(result.get("simulation_status")).startswith("interrupted_"):
                blocked_reasons[_text(result.get("error_type")) or _text(result.get("simulation_status"))] += 1
                break

    stop_reason = STATUS_API_SUBMIT_HARD_TIMEOUT if stop_after_submit_timeout else _stop_reason_from_results(results)
    summary = _summary(
        generated_at=generated_at,
        mode=mode,
        queue_status=queue_status,
        policy_status=policy_status,
        input_queue_rows=len(queue_rows),
        considered_queue_rows=len(selected_rows),
        existing_result_rows=len(existing_rows),
        counters=counters,
        blocked_reasons=blocked_reasons,
        duplicate_queue_ids=duplicate_queue_ids,
        planned_submit_queue_ids=planned_submit_queue_ids,
        planned_poll_queue_ids=planned_poll_queue_ids,
        poll_mode="poll_once" if effective_poll_once else "long_poll",
        poll_attempts_per_url=poll_attempts,
        poll_max_seconds=poll_max_seconds,
        poll_sleep_seconds=poll_sleep_seconds,
        submit_timeout_seconds=effective_submit_timeout,
        submit_cooldown_seconds=effective_submit_cooldown,
        continue_on_submit_timeout=continue_on_submit_timeout,
        submit_success_queue_ids=submit_success_queue_ids,
        submit_timeout_queue_ids=submit_timeout_queue_ids,
        skipped_existing_success_queue_ids=skipped_existing_success_queue_ids,
        poll_failed_blocked_queue_ids=poll_failed_blocked_queue_ids,
        skipped_limit_queue_ids=skipped_limit_queue_ids,
        fetch_missing_alpha_details_queue_ids=fetch_missing_alpha_details_queue_ids,
        fetch_missing_alpha_details_alpha_ids=fetch_missing_alpha_details_alpha_ids,
        blocked_candidates=blocked_candidates,
        stop_reason=stop_reason,
        provenance_guard=provenance_guard,
    )
    return StatefulSimulationRun(results=results, state_records=unique_state_records(state_outputs), summary=summary)


def safe_read_jsonl(path: str | Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    source = Path(path)
    status = _base_status(source)
    if not source.exists():
        status["status"] = "missing"
        return [], status
    text = source.read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        status["status"] = "empty"
        return [], status
    rows: list[dict[str, Any]] = []
    malformed = 0
    for line_number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError:
            malformed += 1
            continue
        if not isinstance(payload, dict):
            malformed += 1
            continue
        payload.setdefault("_source_file", str(source))
        payload.setdefault("_source_line", line_number)
        rows.append(payload)
    status["status"] = "ok"
    status["record_count"] = len(rows)
    status["malformed_lines"] = malformed
    status["skipped_lines"] = malformed
    return rows, status


def safe_read_json(path: str | Path) -> tuple[Any | None, dict[str, Any]]:
    source = Path(path)
    status = _base_status(source)
    if not source.exists():
        status["status"] = "missing"
        return None, status
    text = source.read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        status["status"] = "empty"
        return None, status
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        status["status"] = "malformed"
        status["error"] = str(exc)
        return None, status
    status["status"] = "ok"
    status["record_count"] = 1
    return payload, status


def validate_policy(policy: Mapping[str, Any], policy_status: Mapping[str, Any]) -> list[str]:
    reasons: list[str] = []
    if policy_status.get("status") != "ok":
        reasons.append(f"policy_file_{policy_status.get('status', 'unknown')}")
    if policy.get("auto_submit_allowed") is True:
        reasons.append("policy_auto_submit_allowed_true")
    if policy.get("policy_status") != "controlled_simulation":
        reasons.append("policy_status_not_controlled_simulation")
    if _numeric_gt(policy.get("max_concurrent_simulations"), 2):
        reasons.append("max_concurrent_simulations_above_2")
    if _numeric_gt(policy.get("max_batch_size"), 10):
        reasons.append("max_batch_size_above_10")
    return _dedupe_ordered(reasons)


def validate_queue_row(row: Mapping[str, Any]) -> list[str]:
    reasons: list[str] = []
    expression = _text(row.get("expression") or row.get("proposed_variant_expression"))
    if row.get("auto_submit_allowed") is True or row.get("submit_alpha_allowed") is True:
        reasons.append("queue_auto_submit_allowed_true")
    if not expression:
        reasons.append("missing_expression")
    return _dedupe_ordered(reasons)


def map_simulation_settings(settings_payload: Mapping[str, Any] | None = None) -> ControlledSimulationSettings:
    settings = _settings_payload(settings_payload)
    return ControlledSimulationSettings(
        region=str(settings["region"]).upper(),
        universe=str(settings["universe"]).upper(),
        instrumentType=_map_choice(settings["instrument_type"], {"Equity": "EQUITY"}, "EQUITY"),
        delay=int(settings["delay"]),
        decay=int(settings["decay"]),
        neutralization=str(settings["neutralization"]).upper(),
        truncation=float(settings["truncation"]),
        pasteurization=_map_choice(settings["pasteurization"], {"On": "ON", "Off": "OFF"}, "ON"),
        unitHandling=_map_choice(settings.get("unit_handling"), {"Verify": "VERIFY"}, "VERIFY"),
        nanHandling=_map_choice(settings.get("nan_handling"), {"Off": "OFF", "On": "ON"}, "OFF"),
        language=_map_choice(settings["language"], {"Fast Expression": "FASTEXPR"}, "FASTEXPR"),
    )


def map_region_config(settings: ControlledSimulationSettings) -> ControlledRegionConfig:
    return ControlledRegionConfig(
        region=str(settings.region or "USA").upper(),
        universe=str(settings.universe or "TOP3000").upper(),
        delay=int(settings.delay or 1),
        neutralization=str(settings.neutralization or "SECTOR").upper(),
    )


def render_markdown_summary(summary: Mapping[str, Any]) -> str:
    lines = [
        "# Template Lab Stateful Simulation Summary",
        "",
        "## Mode",
        "",
        f"- mode: {summary.get('mode')}",
        f"- stop reason: {summary.get('stop_reason') or 'none'}",
        "- Submit Alpha: disabled",
        "- Warning: no Submit Alpha endpoint is called by this sidecar.",
        "- DB written: false",
        "- Recommended batch workflow: submit-only, then poll-later.",
        "",
        "## Counts",
        "",
        f"- input queue rows: {summary.get('input_queue_rows', 0)}",
        f"- considered queue rows: {summary.get('considered_queue_rows', 0)}",
        f"- existing result rows loaded: {summary.get('existing_result_rows_loaded', 0)}",
        f"- skipped existing successes: {summary.get('skipped_existing_successes', 0)}",
        f"- trusted result index loaded: {summary.get('trusted_result_index_loaded')}",
        f"- collision quarantine loaded: {summary.get('collision_quarantine_loaded')}",
        f"- provenance existing success guard enabled: {summary.get('provenance_existing_success_guard_enabled')}",
        f"- existing success candidates considered: {summary.get('existing_success_candidates_considered', 0)}",
        f"- existing success trusted skips: {summary.get('existing_success_trusted_skips', 0)}",
        f"- existing success untrusted blocked skips: {summary.get('existing_success_untrusted_blocked_skips', 0)}",
        f"- existing success quarantine blocked skips: {summary.get('existing_success_quarantine_blocked_skips', 0)}",
        f"- existing pending/running progress_url rows: {summary.get('existing_pending_running_progress_url_rows', 0)}",
        f"- skipped existing pending/running progress_url rows: {summary.get('skipped_existing_pending_running_progress_url', 0)}",
        f"- resume candidates: {summary.get('resume_candidates', 0)}",
        f"- new submissions: {summary.get('new_submissions', 0)}",
        f"- actual new submissions: {summary.get('actual_new_submissions', 0)}",
        f"- planned new submissions: {summary.get('planned_new_submissions', 0)}",
        f"- planned poll attempts: {summary.get('planned_poll_attempts', 0)}",
        f"- poll mode: {summary.get('poll_mode')}",
            f"- poll attempts per URL: {summary.get('poll_attempts_per_url', 0)}",
            f"- poll max seconds: {summary.get('poll_max_seconds', 0)}",
            f"- per-row submit hard timeout seconds: {summary.get('submit_timeout_seconds', 0)}",
            f"- submit cooldown seconds: {summary.get('submit_cooldown_seconds', 0)}",
            f"- continue on submit timeout: {summary.get('continue_on_submit_timeout')}",
        f"- planned skipped rows: {summary.get('planned_skipped_rows', 0)}",
        f"- submit attempts: {summary.get('submit_attempts', 0)}",
        f"- submit successes with progress_url: {summary.get('submit_successes_with_progress_url', 0)}",
        f"- submit timeouts: {summary.get('submit_timeouts', 0)}",
        f"- submit hard timeouts: {summary.get('submit_hard_timeouts', 0)}",
        f"- submit failures without progress_url: {summary.get('submit_failures_without_progress_url', 0)}",
            f"- interrupted after submit: {summary.get('interrupted_after_submit', 0)}",
            f"- interrupted_after_checkpoint: {summary.get('interrupted_after_checkpoint', 0)}",
            f"- interrupted before progress_url: {summary.get('interrupted_before_progress_url', 0)}",
            f"- interrupted during cooldown: {summary.get('interrupted_during_cooldown', 0)}",
            f"- checkpointed progress_url count: {summary.get('checkpointed_progress_url_count', 0)}",
        f"- poll attempts: {summary.get('poll_attempts', 0)}",
        f"- completed successes: {summary.get('completed_successes', 0)}",
        f"- completed with alpha_id: {summary.get('completed_with_alpha_id', 0)}",
        f"- alpha details fetched: {summary.get('alpha_details_fetched_count', 0)}",
        f"- alpha details missing: {summary.get('alpha_details_missing_count', 0)}",
        f"- completed_missing_metrics: {summary.get('completed_missing_metrics_count', 0)}",
        f"- detail fetch attempts: {summary.get('detail_fetch_attempts', 0)}",
        f"- detail fetch successes: {summary.get('detail_fetch_successes', 0)}",
        f"- detail fetch still missing metrics: {summary.get('detail_fetch_still_missing_metrics', 0)}",
        f"- skipped resubmit completed alpha rows: {summary.get('skipped_resubmit_completed_alpha_rows', 0)}",
        f"- still running: {summary.get('still_running', 0)}",
        f"- timeouts with progress_url: {summary.get('timeouts_with_progress_url', 0)}",
        f"- failures without progress_url: {summary.get('failures_without_progress_url', 0)}",
        f"- not_simulated rows: {summary.get('not_simulated_rows', 0)}",
        f"- duplicate queue_ids detected: {summary.get('duplicate_queue_ids_detected', 0)}",
        "",
        "## Duplicate Queue IDs",
        "",
    ]
    duplicates = summary.get("duplicate_queue_ids") if isinstance(summary.get("duplicate_queue_ids"), list) else []
    if duplicates:
        lines.extend(f"- {item.get('queue_id')}: {item.get('count')}" for item in duplicates if isinstance(item, Mapping))
    else:
        lines.append("- None.")
    lines.extend(["", "## Planned Submit Queue IDs", ""])
    planned = summary.get("planned_submit_queue_ids") if isinstance(summary.get("planned_submit_queue_ids"), list) else []
    if planned:
        lines.extend(f"- {queue_id}" for queue_id in planned)
    else:
        lines.append("- None.")
    lines.extend(["", "## Planned Poll Queue IDs", ""])
    planned_poll = summary.get("planned_poll_queue_ids") if isinstance(summary.get("planned_poll_queue_ids"), list) else []
    if planned_poll:
        lines.extend(f"- {queue_id}" for queue_id in planned_poll)
    else:
        lines.append("- None.")
    lines.extend(["", "## Planned Fetch Missing Alpha Details", ""])
    planned_fetch = summary.get("planned_fetch_missing_alpha_details_queue_ids") if isinstance(summary.get("planned_fetch_missing_alpha_details_queue_ids"), list) else []
    planned_fetch_alpha = summary.get("planned_fetch_missing_alpha_details_alpha_ids") if isinstance(summary.get("planned_fetch_missing_alpha_details_alpha_ids"), list) else []
    if planned_fetch:
        for index, queue_id in enumerate(planned_fetch):
            alpha_id = planned_fetch_alpha[index] if index < len(planned_fetch_alpha) else ""
            lines.append(f"- {queue_id}: {alpha_id}")
    else:
        lines.append("- None.")
    lines.extend(["", "## Planner Hygiene", ""])
    lines.append(f"- remaining unprocessed candidates: {summary.get('remaining_unprocessed_candidates_count', 0)}")
    for label, key in (
        ("skipped existing success", "skipped_existing_success_queue_ids"),
        ("poll candidates", "poll_candidates_queue_ids"),
        ("poll failed blocked", "poll_failed_blocked_queue_ids"),
        ("skipped limit", "skipped_limit_queue_ids"),
        ("fetch missing alpha details", "planned_fetch_missing_alpha_details_queue_ids"),
        ("next eligible submit", "next_eligible_submit_candidates"),
    ):
        values = summary.get(key) if isinstance(summary.get(key), list) else []
        lines.append(f"- {label}: {', '.join(str(value) for value in values) if values else 'None'}")
    blocked_candidates = summary.get("blocked_candidates") if isinstance(summary.get("blocked_candidates"), list) else []
    if blocked_candidates:
        lines.append("- blocked candidates:")
        lines.extend(
            f"  - {item.get('queue_id')}: {item.get('reason')}"
            for item in blocked_candidates
            if isinstance(item, Mapping)
        )
    else:
        lines.append("- blocked candidates: None")
    lines.extend(["", "## Submit-Only Batch Section", ""])
    lines.extend(
        [
            f"- planned submit rows: {summary.get('planned_new_submissions', 0)}",
            f"- actual submit attempts: {summary.get('submit_attempts', 0)}",
            f"- submit successes with progress_url: {summary.get('submit_successes_with_progress_url', 0)}",
            f"- submit timeout without progress_url: {summary.get('submit_timeouts', 0)}",
            f"- submit hard timeout without progress_url: {summary.get('submit_hard_timeouts', 0)}",
            f"- submit failures without progress_url: {summary.get('submit_failures_without_progress_url', 0)}",
            f"- checkpointed progress_url count: {summary.get('checkpointed_progress_url_count', 0)}",
            f"- checkpointed lifecycle rows: {summary.get('checkpointed_submit_lifecycle_count', 0)}",
        ]
    )
    lines.extend(["", "### Submit Success Queue IDs", ""])
    submit_success_ids = summary.get("submit_success_queue_ids") if isinstance(summary.get("submit_success_queue_ids"), list) else []
    if submit_success_ids:
        lines.extend(f"- {queue_id}" for queue_id in submit_success_ids)
    else:
        lines.append("- None.")
    lines.extend(["", "### Submit Timeout Queue IDs", ""])
    submit_timeout_ids = summary.get("submit_timeout_queue_ids") if isinstance(summary.get("submit_timeout_queue_ids"), list) else []
    if submit_timeout_ids:
        lines.extend(f"- {queue_id}" for queue_id in submit_timeout_ids)
    else:
        lines.append("- None.")
    lines.extend(["", "## Poll-Later Batch Section", ""])
    lines.extend(
        [
            f"- existing progress_url records loaded: {summary.get('existing_pending_running_progress_url_rows', 0)}",
            f"- poll attempts: {summary.get('poll_attempts', 0)}",
            f"- poll mode: {summary.get('poll_mode')}",
            f"- poll attempts per URL: {summary.get('poll_attempts_per_url', 0)}",
            f"- completed successes: {summary.get('completed_successes', 0)}",
            f"- completed with alpha_id: {summary.get('completed_with_alpha_id', 0)}",
            f"- alpha details fetched: {summary.get('alpha_details_fetched_count', 0)}",
            f"- alpha details missing: {summary.get('alpha_details_missing_count', 0)}",
            f"- completed_missing_metrics: {summary.get('completed_missing_metrics_count', 0)}",
            f"- detail fetch attempts: {summary.get('detail_fetch_attempts', 0)}",
            f"- detail fetch successes: {summary.get('detail_fetch_successes', 0)}",
            f"- detail fetch still missing metrics: {summary.get('detail_fetch_still_missing_metrics', 0)}",
            f"- still running: {summary.get('still_running', 0)}",
            f"- failed lifecycle: {summary.get('timeouts_with_progress_url', 0)}",
            "- new submissions in poll-only: 0",
        ]
    )
    lines.extend(["", "## Blocked Or Skipped Reasons", ""])
    blocked = summary.get("blocked_reasons") if isinstance(summary.get("blocked_reasons"), Mapping) else {}
    if blocked:
        lines.extend(f"- {key}: {value}" for key, value in sorted(blocked.items()))
    else:
        lines.append("- None.")
    lines.extend(["", "## Next Recommended Commands", ""])
    lines.append("Submit-only batch:")
    lines.append(f"```cmd\n{summary.get('recommended_submit_only_command')}\n```")
    lines.append("Poll-only after submit-only:")
    lines.append(f"```cmd\n{summary.get('recommended_poll_only_command')}\n```")
    lines.append("Fetch missing alpha details:")
    lines.append(f"```cmd\n{summary.get('recommended_fetch_missing_alpha_details_command')}\n```")
    lines.append("Bridge completed poll results:")
    lines.append(f"```cmd\n{summary.get('recommended_bridge_command')}\n```")
    lines.extend(["", "## Warning", "", "- Submit Alpha remains manual and disabled in this sidecar.", ""])
    return "\n".join(lines)


def render_state_summary(records: Sequence[SimulationStateRecord], summary: Mapping[str, Any]) -> str:
    counts = Counter(record.state_classification for record in records)
    lines = [
        "# Template Lab Simulation State Summary",
        "",
        f"- generated_at_utc: {summary.get('generated_at_utc')}",
        f"- state records: {len(records)}",
        "- Submit Alpha: disabled",
        "",
        "## State Classifications",
        "",
    ]
    if counts:
        lines.extend(f"- {key}: {value}" for key, value in sorted(counts.items()))
    else:
        lines.append("- None.")
    lines.extend(["", "## Resume/Skip", ""])
    lines.append(f"- should_skip_next: {sum(1 for record in records if record.should_skip_next)}")
    lines.append(f"- should_resume_next: {sum(1 for record in records if record.should_resume_next)}")
    lines.append("")
    return "\n".join(lines)


def write_jsonl(path: str | Path, records: Sequence[Mapping[str, Any]]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_text(
        "".join(json.dumps(_json_safe(record), sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
        newline="\n",
    )
    os.replace(tmp_path, out_path)
    return out_path


def write_jsonl_if_rows(path: str | Path, records: Sequence[Mapping[str, Any]]) -> Path | None:
    if not records:
        return None
    return write_jsonl(path, records)


def write_text(path: str | Path, text: str) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp_path, out_path)
    return out_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run stateful Template Lab simulation sidecar.")
    parser.add_argument("--_submit-one-helper", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--_helper-input", default="", help=argparse.SUPPRESS)
    parser.add_argument("--queue", default=str(DEFAULTS["queue"]))
    parser.add_argument("--policy", default=str(DEFAULTS["policy"]))
    parser.add_argument("--existing-results-glob", default=str(DEFAULTS["existing_results_glob"]))
    parser.add_argument("--out", default=str(DEFAULTS["out"]))
    parser.add_argument("--summary-out", default=str(DEFAULTS["summary_out"]))
    parser.add_argument("--state-out", default=str(DEFAULTS["state_out"]))
    parser.add_argument("--state-summary-out", default=str(DEFAULTS["state_summary_out"]))
    parser.add_argument("--trusted-result-index", default=str(DEFAULTS["trusted_result_index"]))
    parser.add_argument("--collision-quarantine", default=str(DEFAULTS["collision_quarantine"]))
    parser.add_argument("--disable-provenance-existing-success-guard", action="store_true")
    parser.add_argument("--runtime-mode", default=str(DEFAULT_RUNTIME_MODE_PATH))
    parser.add_argument("--allow-live-simulation", action="store_true")
    parser.add_argument("--max-items", type=int, default=None)
    parser.add_argument("--execute", action="store_true", help="Explicitly allow real WorldQuant simulation calls.")
    parser.add_argument("--dry-run", action="store_true", help="Plan only. This is the default unless --execute is used.")
    parser.add_argument("--skip-existing-success", action="store_true", default=True)
    parser.add_argument("--resume-existing", action="store_true", default=True)
    parser.add_argument("--retry-timeout", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--retry-poll-failed", action="store_true")
    parser.add_argument("--fetch-missing-alpha-details", action="store_true")
    parser.add_argument("--submit-only", action="store_true")
    parser.add_argument("--poll-only", action="store_true")
    parser.add_argument("--sync-monitor", action="store_true", help="Submit then synchronously monitor until completion/timeout.")
    parser.add_argument("--poll-once", action="store_true", help="Bound poll-only to one or a few status checks per progress URL.")
    parser.add_argument("--poll-attempts", type=int, default=1)
    parser.add_argument("--poll-max-seconds", type=int, default=30)
    parser.add_argument("--poll-sleep-seconds", type=int, default=5)
    parser.add_argument("--submit-timeout-seconds", type=int, default=None)
    parser.add_argument("--submit-cooldown-seconds", type=int, default=0)
    parser.add_argument("--continue-on-submit-timeout", action="store_true")
    parser.add_argument("--long-poll", action="store_true", help="Use legacy long monitor behavior for poll-only.")
    parser.add_argument("--sync-monitor-poll", action="store_true", help="Alias for --long-poll.")
    parser.add_argument("--max-submit", type=int, default=None)
    parser.add_argument("--max-poll", type=int, default=None)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    if args._submit_one_helper:
        return _submit_one_helper_main(args._helper_input)

    run = run_template_lab_simulation_stateful(
        queue_path=args.queue,
        policy_path=args.policy,
        existing_results_glob=args.existing_results_glob,
        max_items=args.max_items,
        execute=bool(args.execute),
        skip_existing_success=bool(args.skip_existing_success),
        resume_existing=bool(args.resume_existing),
        retry_timeout=bool(args.retry_timeout),
        retry_failed=bool(args.retry_failed),
        retry_poll_failed=bool(args.retry_poll_failed),
        fetch_missing_alpha_details=bool(args.fetch_missing_alpha_details),
        submit_only=bool(args.submit_only),
        poll_only=bool(args.poll_only),
        sync_monitor=bool(args.sync_monitor),
        poll_once=bool(args.poll_once),
        long_poll=bool(args.long_poll or args.sync_monitor_poll),
        poll_attempts=args.poll_attempts,
        poll_max_seconds=args.poll_max_seconds,
        poll_sleep_seconds=args.poll_sleep_seconds,
        submit_timeout_seconds=args.submit_timeout_seconds,
        submit_cooldown_seconds=args.submit_cooldown_seconds,
        continue_on_submit_timeout=bool(args.continue_on_submit_timeout),
        max_submit=args.max_submit,
        max_poll=args.max_poll,
        verbose=bool(args.verbose),
        checkpoint_results_path=args.out if args.execute else None,
        checkpoint_state_path=args.state_out if args.execute else None,
        checkpoint_summary_path=args.summary_out if args.execute else None,
        trusted_result_index=args.trusted_result_index,
        collision_quarantine=args.collision_quarantine,
        disable_provenance_existing_success_guard=bool(args.disable_provenance_existing_success_guard),
        runtime_mode_path=args.runtime_mode,
        allow_live_simulation=bool(args.allow_live_simulation),
    )

    if args.fetch_missing_alpha_details and args.execute and not run.results:
        write_jsonl_if_rows(args.out, run.results)
    else:
        write_jsonl(args.out, run.results)
    write_text(args.summary_out, render_markdown_summary(run.summary))
    write_simulation_state(args.state_out, run.state_records)
    write_text(args.state_summary_out, render_state_summary(run.state_records, run.summary))

    print(f"Template Lab stateful results written: {args.out}")
    print(f"Template Lab stateful summary written: {args.summary_out}")
    print(f"Template Lab simulation state written: {args.state_out}")
    print(f"Template Lab simulation state summary written: {args.state_summary_out}")
    print(f"Mode: {run.summary['mode']}")
    if run.summary.get("stop_reason") == "p11_runtime_safety_lock":
        print("P11 runtime safety lock: blocked")
    print(f"Input queue rows: {run.summary['input_queue_rows']}")
    print(f"Existing result rows loaded: {run.summary['existing_result_rows_loaded']}")
    print(f"Skipped existing successes: {run.summary['skipped_existing_successes']}")
    print(f"Trusted result index loaded: {run.summary.get('trusted_result_index_loaded')}")
    print(f"Collision quarantine loaded: {run.summary.get('collision_quarantine_loaded')}")
    print(f"Existing success candidates considered: {run.summary.get('existing_success_candidates_considered')}")
    print(f"Existing success trusted skips: {run.summary.get('existing_success_trusted_skips')}")
    print(f"Existing success untrusted blocked skips: {run.summary.get('existing_success_untrusted_blocked_skips')}")
    print(f"Existing success quarantine blocked skips: {run.summary.get('existing_success_quarantine_blocked_skips')}")
    print(f"Resume candidates: {run.summary['resume_candidates']}")
    print(f"Planned new submissions: {run.summary['planned_new_submissions']}")
    print(f"Planned submit queue_ids: {run.summary['planned_submit_queue_ids']}")
    print(f"Planned poll queue_ids: {run.summary['planned_poll_queue_ids']}")
    print(f"Poll-failed blocked queue_ids: {run.summary.get('poll_failed_blocked_queue_ids')}")
    print(f"Skipped-limit queue_ids: {run.summary.get('skipped_limit_queue_ids')}")
    print(f"Blocked candidates: {run.summary.get('blocked_candidates')}")
    print(f"Remaining unprocessed candidates: {run.summary.get('remaining_unprocessed_candidates_count')}")
    print(f"Duplicate queue_ids detected: {run.summary['duplicate_queue_ids_detected']}")
    if args.execute and not (args.submit_only or args.poll_only or args.sync_monitor):
        print("Warning: legacy sync monitor mode is active. Submit-only plus poll-later is recommended for Template Lab batch runs.")
    print(f"Per-row submit hard timeout seconds: {run.summary.get('submit_timeout_seconds')}")
    print(f"Submit cooldown seconds: {run.summary.get('submit_cooldown_seconds')}")
    print(f"Submit hard timeouts: {run.summary.get('submit_hard_timeouts')}")
    print("Submit Alpha: disabled")
    if args.execute and run.summary.get("stop_reason") in {"interrupted_with_progress_url", "interrupted_before_progress_url", "interrupted_during_cooldown"}:
        return 130
    if args.execute and run.summary.get("stop_reason") == "p11_runtime_safety_lock":
        return 2
    return 0 if not (args.execute and run.summary.get("safety_refusals")) else 2


def _submit_new(
    simulator: Any,
    row: Mapping[str, Any],
    base: Mapping[str, Any],
    *,
    submit_only: bool,
    verbose: bool,
    submitted_at_utc: str,
    checkpoint: Callable[[Mapping[str, Any]], None] | None = None,
) -> dict[str, Any]:
    expression = _text(row.get("expression") or row.get("proposed_variant_expression"))
    settings = map_simulation_settings(row.get("settings") if isinstance(row.get("settings"), Mapping) else None)
    region = settings.region
    _apply_queue_region_config(simulator, settings)
    _configure_submit_timeout(simulator)
    queue_id = _text(base.get("queue_id"))
    if verbose:
        _console(f"Before submit queue_id={queue_id} region={region} expression={expression[:160]}")
    try:
        progress_url = simulator.submit_simulation(expression, region, settings)
    except KeyboardInterrupt:
        if verbose:
            _console(f"Submit interrupted before progress_url queue_id={queue_id}")
        return _interrupted_before_progress_result(base)
    except Exception as exc:
        if verbose:
            _console(f"Submit exception queue_id={queue_id} exception_type={type(exc).__name__}")
        return _submit_exception_result(base, exc)
    if not progress_url:
        if verbose:
            _console(f"Submit returned no progress_url queue_id={queue_id}")
        return _submit_failed_without_progress_result(base, "submit_simulation_returned_no_progress_url", raw={"submit_simulation_returned": None})
    progress_url = str(progress_url)
    _console(f"submit_simulation returned progress_url={progress_url} queue_id={queue_id}")
    checkpoint_result = _submitted_pending_monitor_result(base, progress_url, submitted_at_utc=submitted_at_utc)
    if checkpoint is not None:
        checkpoint(checkpoint_result)
    if submit_only:
        return {
            **dict(base),
            "simulation_status": STATUS_SUBMITTED_PENDING_MONITOR,
            "simulation_url": progress_url,
            "alpha_id": "",
            "retryable": True,
            "should_resume_next": True,
            "submitted_at_utc": submitted_at_utc,
            "state_classification": STATE_PENDING_RUNNING_WITH_PROGRESS_URL,
            "error_type": STATUS_SUBMIT_ONLY_CHECKPOINTED,
            "error_message": "submit_only_checkpointed_progress_url",
            "raw_result_summary": {
                "progress_url": progress_url,
                "submit_only": True,
                "retryable": True,
                "should_resume_next": True,
                "state_classification": STATE_PENDING_RUNNING_WITH_PROGRESS_URL,
                "lifecycle_status": STATUS_SUBMIT_ONLY_CHECKPOINTED,
            },
        }
    if verbose:
        _console(f"Before monitor queue_id={queue_id} progress_url={progress_url}")
    return _monitor_progress(simulator, row, base, progress_url, verbose=verbose)


def _submit_new_isolated(
    row: Mapping[str, Any],
    base: Mapping[str, Any],
    *,
    submit_timeout_seconds: int,
    submitted_at_utc: str,
    verbose: bool,
    isolated_submit_runner: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if isolated_submit_runner is not None:
        try:
            return isolated_submit_runner(
                row=row,
                base=base,
                submit_timeout_seconds=submit_timeout_seconds,
                submitted_at_utc=submitted_at_utc,
                verbose=verbose,
            )
        except KeyboardInterrupt:
            return _interrupted_before_progress_result(base)

    queue_id = _text(base.get("queue_id"))
    if verbose:
        _console(f"Starting isolated submit worker queue_id={queue_id} timeout_seconds={submit_timeout_seconds}")
    payload = {"row": dict(row), "base": dict(base), "submitted_at_utc": submitted_at_utc, "verbose": bool(verbose)}
    with tempfile.TemporaryDirectory(prefix="template_lab_submit_") as tmp_dir:
        helper_input = Path(tmp_dir) / "submit_input.json"
        helper_input.write_text(json.dumps(payload, ensure_ascii=True, default=str), encoding="utf-8")
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--_submit-one-helper",
            "--_helper-input",
            str(helper_input),
        ]
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        try:
            stdout, stderr = proc.communicate(timeout=max(1, int(submit_timeout_seconds)))
        except subprocess.TimeoutExpired:
            _kill_submit_worker(proc)
            if verbose:
                _console(f"Submit worker hard-timeout queue_id={queue_id} timeout_seconds={submit_timeout_seconds}")
            return _submit_hard_timeout_result(base, submit_timeout_seconds)
        except KeyboardInterrupt:
            _kill_submit_worker(proc)
            if verbose:
                _console(f"Submit worker interrupted before progress_url queue_id={queue_id}")
            return _interrupted_before_progress_result(base)

    if proc.returncode != 0:
        if verbose:
            _console(f"Submit worker failed queue_id={queue_id} exit_code={proc.returncode}")
        return _submit_failed_without_progress_result(
            base,
            f"submit_helper_failed_exit_code_{proc.returncode}",
            status=STATUS_SUBMIT_FAILED_WITHOUT_PROGRESS_URL,
            error_type="api_submit_error",
            raw={"helper_exit_code": proc.returncode, "helper_stderr_present": bool(stderr.strip())},
        )
    try:
        result = _parse_submit_helper_result(stdout)
    except Exception as exc:
        if verbose:
            _console(f"Submit worker returned malformed JSON queue_id={queue_id} exception_type={type(exc).__name__}")
        return _submit_failed_without_progress_result(
            base,
            "submit_helper_returned_malformed_json",
            status=STATUS_SUBMIT_FAILED_WITHOUT_PROGRESS_URL,
            error_type="api_submit_error",
            raw={"exception_type": type(exc).__name__},
        )
    return result


def _submit_one_helper_main(helper_input: str) -> int:
    try:
        assert_worldquant_api_allowed()
        assert_submit_allowed()
    except RuntimeSafetyError as exc:
        print(str(exc), flush=True)
        return 2
    payload = json.loads(Path(helper_input).read_text(encoding="utf-8"))
    row = payload.get("row") if isinstance(payload.get("row"), Mapping) else {}
    base = payload.get("base") if isinstance(payload.get("base"), Mapping) else _base_result(row)
    submitted_at_utc = _text(payload.get("submitted_at_utc")) or _utc_now()
    verbose = bool(payload.get("verbose"))
    simulator = _default_simulator_factory()
    result = _submit_new(
        simulator,
        row,
        base,
        submit_only=True,
        verbose=verbose,
        submitted_at_utc=submitted_at_utc,
        checkpoint=None,
    )
    print(json.dumps(result, ensure_ascii=True, sort_keys=True, default=str), flush=True)
    return 0


def _kill_submit_worker(proc: subprocess.Popen[str]) -> None:
    try:
        proc.kill()
    except Exception:
        pass
    try:
        proc.communicate(timeout=5)
    except Exception:
        pass


def _parse_submit_helper_result(stdout: str) -> dict[str, Any]:
    for line in reversed(stdout.splitlines()):
        stripped = line.strip()
        if not stripped:
            continue
        value = json.loads(stripped)
        if isinstance(value, dict):
            return value
    raise ValueError("submit helper emitted no JSON object")


def _poll_existing(
    simulator: Any,
    row: Mapping[str, Any],
    existing: SimulationStateRecord,
    base: Mapping[str, Any],
    *,
    verbose: bool,
    poll_once: bool,
    poll_attempts: int,
    poll_max_seconds: int,
    poll_sleep_seconds: int,
    sleeper: Callable[[float], None],
) -> dict[str, Any]:
    if verbose:
        _console(f"Polling existing queue_id={base.get('queue_id')} progress_url={existing.simulation_url}")
    poll_base = {**dict(base), "simulation_url": existing.simulation_url}
    if poll_once:
        return _poll_progress_once(
            simulator,
            row,
            poll_base,
            existing.simulation_url,
            verbose=verbose,
            poll_attempts=poll_attempts,
            poll_max_seconds=poll_max_seconds,
            poll_sleep_seconds=poll_sleep_seconds,
            sleeper=sleeper,
        )
    return _monitor_progress(simulator, row, poll_base, existing.simulation_url, verbose=verbose)


def _poll_progress_once(
    simulator: Any,
    row: Mapping[str, Any],
    base: Mapping[str, Any],
    progress_url: str,
    *,
    verbose: bool,
    poll_attempts: int,
    poll_max_seconds: int,
    poll_sleep_seconds: int,
    sleeper: Callable[[float], None],
) -> dict[str, Any]:
    expression = _text(row.get("expression") or row.get("proposed_variant_expression"))
    settings = map_simulation_settings(row.get("settings") if isinstance(row.get("settings"), Mapping) else None)
    region = settings.region
    _apply_queue_region_config(simulator, settings)
    attempts = max(1, int(poll_attempts or 1))
    max_seconds = max(0, int(poll_max_seconds or 0))
    sleep_seconds = max(0, int(poll_sleep_seconds or 0))
    started = time.monotonic()
    last_payload: Mapping[str, Any] = {}
    for attempt in range(1, attempts + 1):
        if max_seconds and time.monotonic() - started > max_seconds:
            break
        try:
            payload = _single_poll_status(simulator, progress_url, expression, region, settings)
        except Exception as exc:
            return _poll_once_error_result(base, progress_url, exc, attempt=attempt)
        last_payload = payload
        result = _poll_once_payload_result(simulator, base, payload, progress_url, attempt=attempt)
        status = _text(result.get("simulation_status"))
        if verbose:
            _console(f"Poll-once queue_id={base.get('queue_id')} status={status} attempt={attempt}/{attempts}")
        if status == "simulation_succeeded" or status == STATUS_POLL_LATER_FAILED:
            return result
        if attempt >= attempts:
            return result
        if attempt < attempts and sleep_seconds:
            if max_seconds and time.monotonic() - started + sleep_seconds > max_seconds:
                break
            sleeper(sleep_seconds)
    return _poll_once_incomplete_result(base, progress_url, last_payload, attempts=attempts)


def _single_poll_status(simulator: Any, progress_url: str, expression: str, region: str, settings: Any) -> Mapping[str, Any]:
    for method_name in ("poll_simulation_once", "get_simulation_status", "poll_once"):
        method = getattr(simulator, method_name, None)
        if callable(method):
            value = method(progress_url, expression, region, settings)
            return _coerce_poll_payload(value, progress_url)
    template_generator = getattr(simulator, "template_generator", None)
    if template_generator is not None and hasattr(template_generator, "make_api_request"):
        response = template_generator.make_api_request("GET", progress_url)
        return _response_poll_payload(response, progress_url)
    session = getattr(simulator, "sess", None)
    if session is not None and hasattr(session, "get"):
        timeout = getattr(simulator, "http_timeout_seconds", None)
        response = session.get(progress_url, timeout=timeout)
        return _response_poll_payload(response, progress_url)
    raise RuntimeError("poll_once_not_supported_by_simulator")


def _run_fetch_missing_alpha_details_mode(
    *,
    selected_rows: Sequence[Mapping[str, Any]],
    queue_rows: Sequence[Mapping[str, Any]],
    queue_status: Mapping[str, Any],
    policy_status: Mapping[str, Any],
    existing_rows: Sequence[Mapping[str, Any]],
    existing_state: Sequence[SimulationStateRecord],
    duplicate_queue_ids: Sequence[tuple[str, int]],
    generated_at: str,
    mode: str,
    dry_run: bool,
    simulator_factory: Callable[[], Any] | None,
    verbose: bool,
    max_items: int | None,
    max_poll: int | None,
    poll_mode: str,
    poll_attempts: int,
    poll_max_seconds: int,
    poll_sleep_seconds: int,
    submit_timeout_seconds: int,
    submit_cooldown_seconds: int,
    continue_on_submit_timeout: bool,
    checkpoint_results_path: str | Path | None,
    checkpoint_state_path: str | Path | None,
    checkpoint_summary_path: str | Path | None,
) -> StatefulSimulationRun:
    counters: Counter[str] = Counter()
    blocked_reasons: Counter[str] = Counter()
    results: list[dict[str, Any]] = []
    state_outputs: list[SimulationStateRecord] = list(existing_state)
    planned_fetch_queue_ids: list[str] = []
    planned_fetch_alpha_ids: list[str] = []
    blocked_candidates: list[dict[str, str]] = []
    candidates: list[tuple[Mapping[str, Any], Mapping[str, Any], dict[str, Any]]] = []

    for row in selected_rows:
        base = _base_result(row)
        existing = _find_missing_alpha_details_row(row, existing_rows)
        queue_id = _text(row.get("queue_id"))
        if existing is None:
            blocked_candidates.append({"queue_id": queue_id, "reason": "no_missing_alpha_details_row"})
            continue
        if max_poll is not None and len(candidates) >= max(0, int(max_poll)):
            blocked_reasons["max_fetch_missing_alpha_details_limit_reached"] += 1
            blocked_candidates.append({"queue_id": queue_id, "reason": "max_fetch_missing_alpha_details_limit_reached"})
            continue
        planned_fetch_queue_ids.append(queue_id)
        planned_fetch_alpha_ids.append(_text(existing.get("alpha_id") or existing.get("regular_alpha_id")))
        candidates.append((row, existing, base))
        if dry_run:
            counters["fetch_missing_alpha_details_candidates"] += 1
            results.append(_dry_run_fetch_alpha_details_result(base, existing))

    simulator = None
    if not dry_run and candidates:
        simulator = (simulator_factory or _default_simulator_factory)()

    if not dry_run:
        for row, existing, base in candidates:
            alpha_id = _text(existing.get("alpha_id") or existing.get("regular_alpha_id"))
            progress_url = _text(existing.get("simulation_url"))
            counters["fetch_missing_alpha_details_candidates"] += 1
            result = _complete_alpha_detail_result(
                simulator,
                {**base, **_preserved_existing_fields(existing)},
                alpha_id,
                progress_url,
                poll_response=existing,
                raw={"fetch_missing_alpha_details": True, "source_status": existing.get("simulation_status")},
            )
            results.append(result)
            _count_runtime_result(result, counters)
            state_outputs.append(merge_state_records(state_record_from_result(existing, seen_at_utc=generated_at), state_record_from_result(result, seen_at_utc=generated_at)))

    for result in results:
        if _text(result.get("raw_result_summary", {}).get("alpha_details_fetched")) == "True" or result.get("raw_result_summary", {}).get("alpha_details_fetched") is True:
            counters["alpha_details_fetched"] += 1
        if _text(result.get("simulation_status")) == "simulation_completed_missing_metrics":
            counters["alpha_details_missing"] += 1
            counters["completed_missing_metrics"] += 1

    summary = _summary(
        generated_at=generated_at,
        mode=mode,
        queue_status=queue_status,
        policy_status=policy_status,
        input_queue_rows=len(queue_rows),
        considered_queue_rows=len(selected_rows),
        existing_result_rows=len(existing_rows),
        counters=counters,
        blocked_reasons=blocked_reasons,
        duplicate_queue_ids=duplicate_queue_ids,
        planned_submit_queue_ids=[],
        planned_poll_queue_ids=[],
        poll_mode=poll_mode,
        poll_attempts_per_url=poll_attempts,
        poll_max_seconds=poll_max_seconds,
        poll_sleep_seconds=poll_sleep_seconds,
        submit_timeout_seconds=submit_timeout_seconds,
        submit_cooldown_seconds=submit_cooldown_seconds,
        continue_on_submit_timeout=continue_on_submit_timeout,
        fetch_missing_alpha_details_queue_ids=planned_fetch_queue_ids,
        fetch_missing_alpha_details_alpha_ids=planned_fetch_alpha_ids,
        blocked_candidates=blocked_candidates,
        stop_reason="" if candidates or dry_run else "no_missing_alpha_details_candidates",
    )
    if not dry_run and candidates:
        _write_runtime_checkpoint(
            checkpoint_results_path=checkpoint_results_path,
            checkpoint_state_path=checkpoint_state_path,
            checkpoint_summary_path=checkpoint_summary_path,
            results=results,
            state_records=state_outputs,
            summary=summary,
            verbose=verbose,
        )
    return StatefulSimulationRun(results=results, state_records=unique_state_records(state_outputs), summary=summary)


def _find_missing_alpha_details_row(queue_row: Mapping[str, Any], existing_rows: Sequence[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    queue_id = _text(queue_row.get("queue_id"))
    if not queue_id:
        return None
    for row in reversed(existing_rows):
        if _text(row.get("queue_id")) != queue_id:
            continue
        if not _text(row.get("alpha_id") or row.get("regular_alpha_id")):
            continue
        if _has_required_metrics(row):
            continue
        if _text(row.get("simulation_url") or row.get("progress_url")) and _is_pending_alpha_detail_status(row):
            continue
        return row
    return None


def _is_pending_alpha_detail_status(row: Mapping[str, Any]) -> bool:
    status = _text(row.get("simulation_status") or row.get("latest_status") or row.get("status")).lower()
    raw = row.get("raw_result_summary") if isinstance(row.get("raw_result_summary"), Mapping) else {}
    raw_status = _text(raw.get("state_classification") or raw.get("lifecycle_status")).lower()
    pending_statuses = {
        STATUS_SUBMITTED_PENDING_MONITOR,
        STATUS_STILL_RUNNING_WITH_PROGRESS_URL,
        STATUS_PENDING_RUNNING_WITH_PROGRESS_URL,
        STATUS_POLL_LATER_PENDING,
        STATUS_POLL_LATER_RUNNING,
        STATUS_POLL_ONCE_PENDING,
        STATUS_POLL_ONCE_RUNNING,
        STATUS_POLL_ONCE_INCOMPLETE,
        STATUS_SUBMIT_ONLY_CHECKPOINTED,
        "submitted_pending_poll",
    }
    return status in pending_statuses or raw_status in {STATE_PENDING_RUNNING_WITH_PROGRESS_URL, STATUS_SUBMIT_ONLY_CHECKPOINTED}


def _dry_run_fetch_alpha_details_result(base: Mapping[str, Any], existing: Mapping[str, Any]) -> dict[str, Any]:
    return {
        **dict(base),
        **_preserved_existing_fields(existing),
        "simulation_status": "dry_run_fetch_missing_alpha_details_planned",
        "alpha_id": _text(existing.get("alpha_id") or existing.get("regular_alpha_id")),
        "simulation_url": _text(existing.get("simulation_url")),
        "retryable": True,
        "should_fetch_alpha_details_next": True,
        "error_type": "alpha_details_missing",
        "error_message": "alpha_details_missing",
        "raw_result_summary": {"dry_run": True, "fetch_missing_alpha_details": True},
        "submitted_alpha": False,
        "auto_submit_allowed": False,
    }


def _detail_fetch_planned_result(base: Mapping[str, Any], existing: SimulationStateRecord) -> dict[str, Any]:
    return {
        **dict(base),
        "simulation_status": "completed_missing_metrics",
        "alpha_id": existing.alpha_id,
        "simulation_url": existing.simulation_url,
        "retryable": True,
        "should_resume_next": False,
        "should_retry_submit_next": False,
        "should_fetch_alpha_details_next": True,
        "fetch_missing_alpha_details_candidate": True,
        "error_type": "alpha_details_missing",
        "error_message": "alpha_details_missing",
        "raw_result_summary": {
            "state_classification": STATE_COMPLETED_MISSING_METRICS,
            "fetch_missing_alpha_details_candidate": True,
            "protected_from_resubmit": True,
            "source_status": existing.latest_status,
        },
        "submitted_alpha": False,
        "auto_submit_allowed": False,
    }


def _preserved_existing_fields(existing: Mapping[str, Any]) -> dict[str, Any]:
    preserved: dict[str, Any] = {}
    for key in (
        "queue_id",
        "candidate_id",
        "template_id",
        "expression",
        "template_signature",
        "economic_theme",
        "economic_rationale",
        "generation_mode",
        "field_family",
        "operator_family",
        "balanced_rank",
        "balanced_priority_score",
        "control_group_tag",
        "preflight_status",
        "simulation_url",
        "sharpe",
        "fitness",
        "returns",
        "turnover",
        "drawdown",
        "margin",
        "long_count",
        "short_count",
        "checks",
    ):
        value = existing.get(key)
        if value not in (None, ""):
            preserved[key] = value
    return preserved


def _response_poll_payload(response: Any, progress_url: str) -> Mapping[str, Any]:
    status_code = getattr(response, "status_code", None)
    try:
        payload = response.json()
    except Exception:
        payload = {}
    if not isinstance(payload, Mapping):
        payload = {}
    return {"http_status": status_code, "response": dict(payload), "progress_url": progress_url}


def _coerce_poll_payload(value: Any, progress_url: str) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        payload = dict(value)
        payload.setdefault("progress_url", progress_url)
        return payload
    return {"response": value, "progress_url": progress_url}


def _monitor_progress(simulator: Any, row: Mapping[str, Any], base: Mapping[str, Any], progress_url: str, *, verbose: bool) -> dict[str, Any]:
    expression = _text(row.get("expression") or row.get("proposed_variant_expression"))
    settings = map_simulation_settings(row.get("settings") if isinstance(row.get("settings"), Mapping) else None)
    region = settings.region
    _apply_queue_region_config(simulator, settings)
    queue_id = _text(base.get("queue_id"))
    try:
        result = simulator.monitor_simulation(
            progress_url,
            expression,
            region,
            settings,
            progress_callback=_make_console_progress_callback(queue_id) if verbose else None,
        )
    except KeyboardInterrupt:
        if verbose:
            _console(f"Monitor interrupted queue_id={queue_id} progress_url={progress_url}")
        return _interrupted_with_progress_result(base, progress_url)
    except Exception as exc:
        return {
            **dict(base),
            "simulation_status": "simulation_failed",
            "simulation_url": progress_url,
            "retryable": True,
            "error_type": "api_monitor_error",
            "error_message": str(exc),
            "raw_result_summary": {"exception_type": type(exc).__name__, "progress_url": progress_url, "retryable": True},
        }
    return _result_from_simulation({**dict(base), "simulation_url": progress_url}, result, progress_url=progress_url)


def _result_from_simulation(base: Mapping[str, Any], result: Any, *, progress_url: str = "") -> dict[str, Any]:
    success = bool(getattr(result, "success", False))
    error_message = _text(getattr(result, "error_message", ""))
    simulation_url = _text(getattr(result, "simulation_url", "")) or progress_url
    raw_summary = _simulation_raw_summary(result, success)
    if simulation_url:
        raw_summary.setdefault("progress_url", simulation_url)
    pending_status = _pending_monitor_status(raw_summary, error_message)
    if pending_status:
        return {
            **dict(base),
            "simulation_status": pending_status,
            "alpha_id": "",
            "simulation_url": simulation_url,
            "error_type": pending_status,
            "error_message": error_message or pending_status,
            "raw_result_summary": {**raw_summary, "retryable": True, "should_resume_next": True},
            "retryable": True,
            "should_resume_next": True,
            "submitted_alpha": False,
            "auto_submit_allowed": False,
        }
    status = "simulation_succeeded" if success else STATUS_POLL_LATER_FAILED if simulation_url else "simulation_failed"
    return {
        **dict(base),
        "simulation_status": status,
        "alpha_id": _text(getattr(result, "alpha_id", "")),
        "simulation_url": simulation_url,
        "sharpe": _metric(result, "sharpe"),
        "fitness": _metric(result, "fitness"),
        "returns": _metric(result, "returns"),
        "turnover": _metric(result, "turnover"),
        "drawdown": _metric(result, "drawdown"),
        "margin": _metric(result, "margin"),
        "long_count": _metric(result, "longCount"),
        "short_count": _metric(result, "shortCount"),
        "error_message": error_message,
        "raw_result_summary": raw_summary,
        "submitted_alpha": False,
        "auto_submit_allowed": False,
    }


def _poll_once_payload_result(simulator: Any, base: Mapping[str, Any], payload: Mapping[str, Any], progress_url: str, *, attempt: int) -> dict[str, Any]:
    response = payload.get("response") if isinstance(payload.get("response"), Mapping) else payload
    if not isinstance(response, Mapping):
        response = {}
    http_status = payload.get("http_status")
    status = _text(response.get("status") or payload.get("status")).upper()
    progress = response.get("progress", payload.get("progress"))
    alpha_id = _extract_alpha_id(response)
    raw = {
        "progress_url": progress_url,
        "poll_once": True,
        "poll_count": attempt,
        "api_status": status or "UNKNOWN",
        "http_status": http_status,
        "progress": progress,
        "response": dict(response),
    }
    if http_status and int(http_status) not in {200, 201}:
        return _poll_once_lifecycle_result(
            base,
            progress_url,
            "poll_once_api_error",
            raw={**raw, "retryable": True, "should_resume_next": True},
            error_message=f"poll_once_http_status_{http_status}",
        )
    if status == "COMPLETE":
        if not alpha_id:
            return _poll_once_lifecycle_result(
                base,
                progress_url,
                STATUS_POLL_ONCE_INCOMPLETE,
                raw={**raw, "retryable": True, "should_resume_next": True},
                error_message="poll_once_complete_missing_alpha_id",
            )
        return _complete_alpha_detail_result(
            simulator,
            base,
            alpha_id,
            progress_url,
            poll_response=response,
            raw={**raw, "success": True},
        )
    if status in {"FAIL", "FAILED", "ERROR"}:
        return {
            **dict(base),
            "simulation_status": STATUS_POLL_LATER_FAILED,
            "alpha_id": alpha_id,
            "simulation_url": progress_url,
            "retryable": True,
            "should_resume_next": True,
            "error_type": STATUS_POLL_LATER_FAILED,
            "error_message": _text(response.get("message")) or STATUS_POLL_LATER_FAILED,
            "raw_result_summary": {**raw, "success": False, "retryable": True, "should_resume_next": True},
            "submitted_alpha": False,
            "auto_submit_allowed": False,
        }
    if status in {"RUNNING", "IN_PROGRESS", "PROCESSING"}:
        return _poll_once_lifecycle_result(base, progress_url, STATUS_POLL_ONCE_RUNNING, raw=raw)
    if status in {"PENDING", "CREATED", "SUBMITTED", "QUEUED", "UNKNOWN", ""} or "progress" in response:
        return _poll_once_lifecycle_result(base, progress_url, STATUS_POLL_ONCE_PENDING, raw=raw)
    return _poll_once_lifecycle_result(base, progress_url, STATUS_POLL_ONCE_INCOMPLETE, raw=raw, error_message=f"poll_once_status_{status}")


def _poll_once_incomplete_result(base: Mapping[str, Any], progress_url: str, payload: Mapping[str, Any], *, attempts: int) -> dict[str, Any]:
    raw = dict(payload)
    raw.update({"progress_url": progress_url, "poll_once": True, "poll_count": attempts, "retryable": True, "should_resume_next": True})
    return _poll_once_lifecycle_result(base, progress_url, STATUS_POLL_ONCE_INCOMPLETE, raw=raw)


def _poll_once_lifecycle_result(
    base: Mapping[str, Any],
    progress_url: str,
    status: str,
    *,
    raw: Mapping[str, Any],
    error_message: str = "",
) -> dict[str, Any]:
    return {
        **dict(base),
        "simulation_status": status,
        "alpha_id": "",
        "simulation_url": progress_url,
        "retryable": True,
        "should_resume_next": True,
        "error_type": status,
        "error_message": error_message or status,
        "raw_result_summary": {**dict(raw), "retryable": True, "should_resume_next": True, "state_classification": STATE_PENDING_RUNNING_WITH_PROGRESS_URL},
        "submitted_alpha": False,
        "auto_submit_allowed": False,
    }


def _poll_once_error_result(base: Mapping[str, Any], progress_url: str, exc: Exception, *, attempt: int) -> dict[str, Any]:
    return _poll_once_lifecycle_result(
        base,
        progress_url,
        "poll_once_api_error",
        raw={"exception_type": type(exc).__name__, "progress_url": progress_url, "poll_once": True, "poll_count": attempt},
        error_message=str(exc),
    )


def _extract_alpha_id(response: Mapping[str, Any]) -> str:
    alpha = response.get("alpha")
    if isinstance(alpha, str):
        return alpha
    if isinstance(alpha, Mapping):
        return _text(alpha.get("id") or alpha.get("alpha_id"))
    return _text(response.get("alpha_id") or response.get("alphaId") or response.get("regular_alpha_id"))


def _complete_alpha_detail_result(
    simulator: Any,
    base: Mapping[str, Any],
    alpha_id: str,
    progress_url: str,
    *,
    poll_response: Mapping[str, Any],
    raw: Mapping[str, Any],
) -> dict[str, Any]:
    poll_metrics = _metrics_from_poll_response(poll_response)
    details = _fetch_alpha_details(simulator, alpha_id)
    detail_metrics = _metrics_from_alpha_details(details) if isinstance(details, Mapping) else {}
    metrics = _merge_metrics(poll_metrics, detail_metrics)
    detail_fetched = isinstance(details, Mapping) and bool(details)
    if _has_required_metrics(metrics):
        return {
            **dict(base),
            "simulation_status": "simulation_succeeded",
            "alpha_id": alpha_id,
            "simulation_url": progress_url,
            **metrics,
            **_checks_from_alpha_details(details),
            "error_message": "",
            "raw_result_summary": {
                **dict(raw),
                "success": True,
                "retryable": False,
                "should_resume_next": False,
                "alpha_details_fetched": detail_fetched,
                "alpha_details_missing": False,
            },
            "retryable": False,
            "should_resume_next": False,
            "should_fetch_alpha_details_next": False,
            "submitted_alpha": False,
            "auto_submit_allowed": False,
        }
    return _completed_missing_metrics_result(
        base,
        alpha_id,
        progress_url,
        metrics=metrics,
        raw={
            **dict(raw),
            "success": True,
            "retryable": True,
            "should_resume_next": False,
            "alpha_details_fetched": detail_fetched,
            "alpha_details_missing": True,
        },
    )


def _completed_missing_metrics_result(
    base: Mapping[str, Any],
    alpha_id: str,
    progress_url: str,
    *,
    metrics: Mapping[str, Any] | None = None,
    raw: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        **dict(base),
        "simulation_status": "simulation_completed_missing_metrics",
        "alpha_id": alpha_id,
        "simulation_url": progress_url,
        **_merge_metrics(_empty_metrics(), metrics or {}),
        "retryable": True,
        "should_resume_next": False,
        "should_retry_submit_next": False,
        "should_fetch_alpha_details_next": True,
        "fetch_missing_alpha_details_candidate": True,
        "error_type": "alpha_details_missing",
        "error_message": "alpha_details_missing",
        "raw_result_summary": {
            **dict(raw or {}),
            "state_classification": STATE_COMPLETED_MISSING_METRICS,
            "retryable": True,
            "should_resume_next": False,
            "should_fetch_alpha_details_next": True,
        },
        "submitted_alpha": False,
        "auto_submit_allowed": False,
    }


def _fetch_alpha_details(simulator: Any, alpha_id: str) -> Mapping[str, Any] | None:
    if not alpha_id:
        return None
    for method_name in ("fetch_alpha_details", "get_alpha_details", "fetch_alpha", "get_alpha"):
        method = getattr(simulator, method_name, None)
        if callable(method):
            return _coerce_alpha_details(method(alpha_id))
    template_generator = getattr(simulator, "template_generator", None)
    if template_generator is not None and hasattr(template_generator, "make_api_request"):
        return _coerce_alpha_details(template_generator.make_api_request("GET", f"https://api.worldquantbrain.com/alphas/{alpha_id}"))
    for attr in ("sess", "session"):
        session = getattr(simulator, attr, None)
        if session is not None and hasattr(session, "get"):
            timeout = getattr(simulator, "http_timeout_seconds", None)
            return _coerce_alpha_details(session.get(f"https://api.worldquantbrain.com/alphas/{alpha_id}", timeout=timeout))
    return None


def _coerce_alpha_details(value: Any) -> Mapping[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, Mapping):
        return value
    if hasattr(value, "json"):
        try:
            payload = value.json()
        except Exception:
            return None
        return payload if isinstance(payload, Mapping) else None
    payload: dict[str, Any] = {}
    for key in ("id", "alpha_id", "is", "regular", "settings", "checks", "grade", "status"):
        if hasattr(value, key):
            payload[key] = getattr(value, key)
    return payload or None


def _metrics_from_poll_response(response: Mapping[str, Any]) -> dict[str, Any]:
    return _metrics_from_alpha_details(response)


def _metrics_from_alpha_details(payload: Mapping[str, Any] | None) -> dict[str, Any]:
    metrics = _empty_metrics()
    for source in _alpha_detail_metric_sources(payload):
        for key, aliases in {
            "sharpe": ("sharpe",),
            "fitness": ("fitness",),
            "returns": ("returns",),
            "turnover": ("turnover",),
            "drawdown": ("drawdown",),
            "margin": ("margin",),
            "long_count": ("longCount", "long_count", "long_count"),
            "short_count": ("shortCount", "short_count"),
        }.items():
            if metrics.get(key) is None:
                metrics[key] = _metric_from_mapping(source, *aliases)
    return metrics


def _alpha_detail_metric_sources(payload: Mapping[str, Any] | None) -> list[Mapping[str, Any]]:
    if not isinstance(payload, Mapping):
        return []
    sources: list[Mapping[str, Any]] = [payload]
    for key in ("is", "regular", "alpha"):
        child = payload.get(key)
        if isinstance(child, Mapping):
            sources.append(child)
            nested_is = child.get("is")
            if isinstance(nested_is, Mapping):
                sources.append(nested_is)
            nested_regular = child.get("regular")
            if isinstance(nested_regular, Mapping):
                sources.append(nested_regular)
                nested_regular_is = nested_regular.get("is")
                if isinstance(nested_regular_is, Mapping):
                    sources.append(nested_regular_is)
    return sources


def _checks_from_alpha_details(payload: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        return {}
    out: dict[str, Any] = {}
    for key in ("checks", "grade"):
        if key in payload:
            out[key] = payload.get(key)
    regular = payload.get("regular")
    if isinstance(regular, Mapping):
        for key in ("checks", "grade"):
            if key in regular and key not in out:
                out[key] = regular.get(key)
    return out


def _empty_metrics() -> dict[str, Any]:
    return {
        "sharpe": None,
        "fitness": None,
        "returns": None,
        "turnover": None,
        "drawdown": None,
        "margin": None,
        "long_count": None,
        "short_count": None,
    }


def _merge_metrics(*metrics_payloads: Mapping[str, Any]) -> dict[str, Any]:
    merged = _empty_metrics()
    for payload in metrics_payloads:
        for key in merged:
            value = payload.get(key)
            if value not in (None, ""):
                merged[key] = value
    return merged


def _has_required_metrics(row: Mapping[str, Any]) -> bool:
    return all(row.get(key) not in (None, "") for key in ("sharpe", "fitness", "returns", "turnover", "drawdown"))


def _metric_from_mapping(source: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in source:
            return source.get(key)
    return None


def _pending_monitor_status(raw_summary: Mapping[str, Any], error_message: str) -> str:
    if raw_summary.get("success") is True:
        return ""
    text = f"{error_message} {json.dumps(raw_summary, sort_keys=True, default=str)}".lower()
    if any(marker in text for marker in ("running", "pending", "progress")) and not any(
        marker in text for marker in ("failed", "invalid", "timeout")
    ):
        if "running" in text:
            return STATUS_POLL_LATER_RUNNING
        if "pending" in text:
            return STATUS_POLL_LATER_PENDING
        return STATUS_STILL_RUNNING_WITH_PROGRESS_URL
    return ""


def _simulation_raw_summary(result: Any, success: bool) -> dict[str, Any]:
    raw_data = _text(getattr(result, "raw_data", ""))
    summary: dict[str, Any] = {
        "success": success,
        "error_classification": _text(getattr(result, "error_classification", "")),
        "has_raw_data": bool(raw_data),
        "has_checks": bool(getattr(result, "checks", "") or ""),
    }
    if raw_data:
        try:
            decoded = json.loads(raw_data)
        except json.JSONDecodeError:
            decoded = {}
        if isinstance(decoded, Mapping):
            for key in ("last_http_status", "last_response_text", "progress_url", "stale_progress_warning", "poll_count", "duration_seconds"):
                if key in decoded:
                    summary[key] = decoded[key]
    return summary


def _default_simulator_factory() -> Any:
    runner = _load_tool_module("run_controlled_simulation_queue")
    brain_client = runner.HeadlessBrainClient()
    brain_client.setup_auth()
    SimulatorTester = _load_core_module("simulator_tester").SimulatorTester
    region_configs = {"USA": ControlledRegionConfig(region="USA", universe="TOP3000", delay=1, neutralization="SECTOR")}
    return SimulatorTester(session=brain_client.sess, region_configs=region_configs, template_generator=brain_client)


def _load_tool_module(module_name: str) -> Any:
    tools_dir = ROOT / "generation_two" / "tools"
    package_name = "_template_lab_stateful_tools"
    return _load_module(package_name, tools_dir, module_name)


def _load_core_module(module_name: str) -> Any:
    package_name = "_template_lab_stateful_core"
    return _load_module(package_name, CORE_DIR, module_name)


def _load_module(package_name: str, module_dir: Path, module_name: str) -> Any:
    if package_name not in sys.modules:
        package = types.ModuleType(package_name)
        package.__path__ = [str(module_dir)]  # type: ignore[attr-defined]
        sys.modules[package_name] = package
    full_name = f"{package_name}.{module_name}"
    if full_name in sys.modules:
        return sys.modules[full_name]
    spec = importlib.util.spec_from_file_location(full_name, module_dir / f"{module_name}.py")
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load module: {module_name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[full_name] = module
    spec.loader.exec_module(module)
    return module


def _apply_queue_region_config(simulator: Any, settings: ControlledSimulationSettings) -> None:
    region_configs = getattr(simulator, "region_configs", None)
    if isinstance(region_configs, dict):
        region_configs[settings.region] = map_region_config(settings)


def _base_result(row: Mapping[str, Any]) -> dict[str, Any]:
    settings = row.get("settings") if isinstance(row.get("settings"), Mapping) else _settings_payload(None)
    result = {
        "queue_id": _text(row.get("queue_id")),
        "candidate_id": _text(row.get("candidate_id")),
        "template_id": _text(row.get("template_id")),
        "expression": _text(row.get("expression") or row.get("proposed_variant_expression")),
        "settings": dict(settings),
        "source_alpha_id": _text(row.get("source_alpha_id")),
        "safe_queue_id": _text(row.get("safe_queue_id")),
        "simulation_status": "",
        "alpha_id": "",
        "simulation_url": "",
        "sharpe": None,
        "fitness": None,
        "returns": None,
        "turnover": None,
        "drawdown": None,
        "margin": None,
        "long_count": None,
        "short_count": None,
        "error_message": "",
        "raw_result_summary": {},
        "retryable": False,
        "auto_submit_allowed": False,
        "submitted_alpha": False,
    }
    for key in (
        "template_signature",
        "economic_theme",
        "economic_rationale",
        "generation_mode",
        "field_family",
        "operator_family",
        "balanced_rank",
        "balanced_priority_score",
        "control_group_tag",
        "preflight_status",
    ):
        if key in row:
            result[key] = row.get(key)
    return result


def _existing_skip_result(
    base: Mapping[str, Any],
    existing: SimulationStateRecord,
    *,
    existing_rows: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    result = {
        **dict(base),
        "simulation_status": "skipped_existing_success",
        "alpha_id": existing.alpha_id,
        "simulation_url": existing.simulation_url,
        "error_message": "existing_completed_success_with_alpha_id",
        "raw_result_summary": {"state_classification": existing.state_classification, "source_file": existing.source_file},
    }
    preserved = _preserved_metrics_from_existing_rows(
        existing_rows,
        queue_id=_text(base.get("queue_id")),
        alpha_id=existing.alpha_id,
        expression=_text(base.get("expression")),
    )
    if not preserved:
        preserved = _preserved_metrics_from_existing_source(existing.source_file, queue_id=_text(base.get("queue_id")), alpha_id=existing.alpha_id)
    for key, value in preserved.items():
        if key in {"source_file", "source_status"}:
            continue
        if result.get(key) in (None, "") and value not in (None, ""):
            result[key] = value
    if _has_required_metrics(result):
        result["simulation_status"] = "skipped_existing_success_with_metrics"
        result["metric_preserved_from_existing_success"] = bool(preserved)
        result["existing_success_alpha_id"] = existing.alpha_id
        result["existing_success_source_file"] = _text(preserved.get("source_file") or existing.source_file)
        result["existing_success_source_status"] = _text(preserved.get("source_status") or existing.latest_status)
        result["raw_result_summary"] = {
            **dict(result["raw_result_summary"]),
            "metric_preserved_from_existing_success": bool(preserved),
            "existing_success_source_status": result["existing_success_source_status"],
        }
    return {
        **result,
    }


def _preserved_metrics_from_existing_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    queue_id: str,
    alpha_id: str,
    expression: str = "",
) -> dict[str, Any]:
    best: dict[str, Any] = {}
    best_score = -1
    for row in rows:
        if alpha_id and _text(row.get("alpha_id") or row.get("regular_alpha_id")) != alpha_id:
            continue
        if not alpha_id and queue_id and _text(row.get("queue_id")) != queue_id:
            continue
        if not alpha_id and expression and _text(row.get("expression") or row.get("proposed_variant_expression")) != expression:
            continue
        if _text(row.get("simulation_status")) not in {"simulation_succeeded", "simulated_success", "success", "completed", "complete"}:
            continue
        score = sum(1 for key in ("sharpe", "fitness", "returns", "turnover", "drawdown", "margin", "long_count", "short_count") if row.get(key) not in (None, ""))
        if score > best_score:
            best = dict(row)
            best_score = score
    if not best:
        return {}
    preserved = {key: best.get(key) for key in ("sharpe", "fitness", "returns", "turnover", "drawdown", "margin", "long_count", "short_count", "checks") if best.get(key) not in (None, "")}
    preserved["source_file"] = _text(best.get("_source_file") or best.get("source_file"))
    preserved["source_status"] = _text(best.get("simulation_status") or best.get("latest_status") or best.get("status"))
    return preserved


def _preserved_metrics_from_existing_source(source_file: str, *, queue_id: str, alpha_id: str) -> dict[str, Any]:
    for source in _dedupe_ordered([part.strip() for part in _text(source_file).split(";") if part.strip()]):
        path = Path(source)
        if not path.exists() or not path.is_file():
            alt = Path(source.replace("\\", "/"))
            path = alt if alt.exists() and alt.is_file() else path
        if not path.exists() or not path.is_file():
            continue
        rows, _status = safe_read_jsonl(path)
        best: dict[str, Any] = {}
        best_score = -1
        for row in rows:
            if alpha_id and _text(row.get("alpha_id") or row.get("regular_alpha_id")) != alpha_id:
                continue
            if not alpha_id and queue_id and _text(row.get("queue_id")) != queue_id:
                continue
            if _text(row.get("simulation_status")) not in {"simulation_succeeded", "simulated_success", "success", "completed", "complete"}:
                continue
            score = sum(1 for key in ("sharpe", "fitness", "returns", "turnover", "drawdown", "margin", "long_count", "short_count") if row.get(key) not in (None, ""))
            if score > best_score:
                best = dict(row)
                best_score = score
        if best:
            preserved = {key: best.get(key) for key in ("sharpe", "fitness", "returns", "turnover", "drawdown", "margin", "long_count", "short_count", "checks") if best.get(key) not in (None, "")}
            preserved["source_file"] = str(path)
            preserved["source_status"] = _text(best.get("simulation_status") or best.get("latest_status") or best.get("status"))
            return preserved
    return {}


def _existing_failure_skip_result(base: Mapping[str, Any], existing: SimulationStateRecord) -> dict[str, Any]:
    return {
        **dict(base),
        "simulation_status": "skipped_existing_failed_invalid_expression" if _is_invalid_failure(existing) else "failed_without_retry_permission",
        "simulation_url": existing.simulation_url,
        "retryable": True,
        "error_type": "blocked_by_retry_policy" if not _is_invalid_failure(existing) else "invalid_expression_without_progress_url",
        "error_message": existing.reason or "existing_failure_not_retried",
        "raw_result_summary": {
            "state_classification": existing.state_classification,
            "source_file": existing.source_file,
            "blocked_by_retry_policy": not _is_invalid_failure(existing),
            "retryable": not _is_invalid_failure(existing),
        },
    }


def _existing_resume_available_result(base: Mapping[str, Any], existing: SimulationStateRecord) -> dict[str, Any]:
    return {
        **dict(base),
        "simulation_status": "skipped_resume_available",
        "simulation_url": existing.simulation_url,
        "error_message": "existing_timeout_has_progress_url_use_resume_existing_or_retry_timeout",
        "raw_result_summary": {"state_classification": existing.state_classification, "source_file": existing.source_file},
    }


def _existing_progress_url_skip_result(base: Mapping[str, Any], existing: SimulationStateRecord) -> dict[str, Any]:
    return {
        **dict(base),
        "simulation_status": "skipped_existing_pending_running_progress_url",
        "simulation_url": existing.simulation_url,
        "alpha_id": "",
        "retryable": True,
        "error_message": "existing_progress_url_not_resubmitted_use_poll_only",
        "raw_result_summary": {
            "state_classification": existing.state_classification,
            "source_file": existing.source_file,
            "should_resume_next": True,
            "retryable": True,
        },
    }


def _dry_run_resume_result(base: Mapping[str, Any], existing: SimulationStateRecord) -> dict[str, Any]:
    return {
        **dict(base),
        "simulation_status": "dry_run_resume_planned",
        "simulation_url": existing.simulation_url,
        "error_message": "",
        "raw_result_summary": {
            "mode": "dry_run",
            "state_classification": existing.state_classification,
            "warning": "dry-run only; no WorldQuant call and no Submit Alpha action",
        },
    }


def _dry_run_submit_result(base: Mapping[str, Any], existing: SimulationStateRecord | None) -> dict[str, Any]:
    return {
        **dict(base),
        "simulation_status": "dry_run_submit_planned",
        "error_message": "",
        "raw_result_summary": {
            "mode": "dry_run",
            "prior_state_classification": existing.state_classification if existing else STATE_NOT_SIMULATED,
            "warning": "dry-run only; no WorldQuant call and no Submit Alpha action",
        },
    }


def _poll_only_no_progress_result(base: Mapping[str, Any], existing: SimulationStateRecord | None) -> dict[str, Any]:
    return {
        **dict(base),
        "simulation_status": "poll_only_no_progress_url",
        "error_message": "poll_only_requires_existing_progress_url",
        "raw_result_summary": {"prior_state_classification": existing.state_classification if existing else STATE_NOT_SIMULATED},
    }


def _poll_failed_lifecycle_skip_result(base: Mapping[str, Any], existing: SimulationStateRecord) -> dict[str, Any]:
    return {
        **dict(base),
        "simulation_status": STATUS_POLL_LATER_FAILED,
        "simulation_url": existing.simulation_url,
        "alpha_id": existing.alpha_id,
        "retryable": True,
        "should_resume_next": False,
        "error_type": STATUS_POLL_LATER_FAILED,
        "error_message": "poll_failed_lifecycle_retry_requires_flag",
        "raw_result_summary": {
            "prior_state_classification": existing.state_classification,
            "prior_status": existing.latest_status,
            "prior_reason": existing.reason,
            "retryable": True,
            "should_resume_next": False,
            "retry_poll_failed_required": True,
        },
    }


def _limit_skip_result(base: Mapping[str, Any], reason: str) -> dict[str, Any]:
    return {
        **dict(base),
        "simulation_status": "skipped_limit",
        "error_message": reason,
        "raw_result_summary": {"limit_reason": reason},
    }


def _submitted_pending_monitor_result(base: Mapping[str, Any], progress_url: str, *, submitted_at_utc: str) -> dict[str, Any]:
    return {
        **dict(base),
        "simulation_status": STATUS_SUBMITTED_PENDING_MONITOR,
        "simulation_url": progress_url,
        "alpha_id": "",
        "retryable": True,
        "should_resume_next": True,
        "submitted_at_utc": submitted_at_utc,
        "state_classification": STATE_PENDING_RUNNING_WITH_PROGRESS_URL,
        "error_type": STATUS_SUBMITTED_PENDING_MONITOR,
        "error_message": "submitted_progress_url_checkpoint",
        "raw_result_summary": {
            "progress_url": progress_url,
            "state_classification": STATE_PENDING_RUNNING_WITH_PROGRESS_URL,
            "retryable": True,
            "should_resume_next": True,
            "lifecycle_status": STATUS_SUBMITTED_PENDING_MONITOR,
        },
    }


def _interrupted_with_progress_result(base: Mapping[str, Any], progress_url: str) -> dict[str, Any]:
    return {
        **dict(base),
        "simulation_status": STATUS_INTERRUPTED_WITH_PROGRESS_URL,
        "simulation_url": progress_url,
        "alpha_id": "",
        "retryable": True,
        "error_type": "user_interrupt_after_submit",
        "error_message": "keyboard_interrupt_after_progress_url",
        "raw_result_summary": {
            "progress_url": progress_url,
            "state_classification": STATE_PENDING_RUNNING_WITH_PROGRESS_URL,
            "retryable": True,
            "should_resume_next": True,
        },
    }


def _interrupted_before_progress_result(base: Mapping[str, Any]) -> dict[str, Any]:
    return {
        **dict(base),
        "simulation_status": STATUS_INTERRUPTED_BEFORE_PROGRESS_URL,
        "simulation_url": "",
        "alpha_id": "",
        "retryable": True,
        "should_resume_next": False,
        "should_retry_submit_next": True,
        "error_type": "user_interrupt_before_submit_confirmed",
        "error_message": "keyboard_interrupt_before_progress_url",
        "raw_result_summary": {"retryable": True, "should_resume_next": False, "should_retry_submit_next": True},
    }


def _submit_hard_timeout_result(base: Mapping[str, Any], timeout_seconds: int) -> dict[str, Any]:
    message = f"submit_hard_timeout_after_{max(1, int(timeout_seconds))}_seconds"
    return {
        **dict(base),
        "simulation_status": STATUS_SUBMIT_TIMEOUT_WITHOUT_PROGRESS_URL,
        "simulation_url": "",
        "alpha_id": "",
        "retryable": True,
        "should_resume_next": False,
        "should_retry_submit_next": True,
        "error_type": STATUS_API_SUBMIT_HARD_TIMEOUT,
        "error_message": message,
        "raw_result_summary": {
            "retryable": True,
            "should_resume_next": False,
            "should_retry_submit_next": True,
            "submit_timeout_seconds": max(1, int(timeout_seconds)),
            "lifecycle_status": STATUS_API_SUBMIT_HARD_TIMEOUT,
        },
    }


def _submit_exception_result(base: Mapping[str, Any], exc: Exception) -> dict[str, Any]:
    if _is_timeout_exception(exc):
        return _submit_failed_without_progress_result(
            base,
            "api_submit_timeout",
            status=STATUS_SUBMIT_TIMEOUT_WITHOUT_PROGRESS_URL,
            error_type="api_submit_timeout",
            raw={"exception_type": type(exc).__name__},
        )
    return _submit_failed_without_progress_result(
        base,
        str(exc),
        status=STATUS_SUBMIT_FAILED_WITHOUT_PROGRESS_URL,
        error_type="api_submit_error",
        raw={"exception_type": type(exc).__name__},
    )


def _submit_failed_without_progress_result(
    base: Mapping[str, Any],
    message: str,
    *,
    status: str = STATUS_SUBMIT_FAILED_WITHOUT_PROGRESS_URL,
    error_type: str = STATUS_SUBMIT_FAILED_WITHOUT_PROGRESS_URL,
    raw: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    payload = dict(raw or {})
    payload.update({"retryable": True, "should_resume_next": False, "should_retry_submit_next": True})
    return {
        **dict(base),
        "simulation_status": status,
        "simulation_url": "",
        "alpha_id": "",
        "retryable": True,
        "should_resume_next": False,
        "should_retry_submit_next": True,
        "error_type": error_type,
        "error_message": message,
        "raw_result_summary": payload,
    }


def _state_with_decision(row: Mapping[str, Any], classification: str, generated_at: str, *, reason: str) -> SimulationStateRecord:
    base = state_record_from_result(row, seen_at_utc=generated_at)
    return SimulationStateRecord(
        queue_id=base.queue_id,
        candidate_id=base.candidate_id,
        template_id=base.template_id,
        expression=base.expression,
        expression_hash=base.expression_hash,
        settings_hash=base.settings_hash,
        alpha_id=base.alpha_id,
        simulation_url=base.simulation_url,
        latest_status=classification,
        state_classification=classification,
        source_file=base.source_file,
        first_seen_at_utc=base.first_seen_at_utc,
        last_seen_at_utc=generated_at,
        submit_count=base.submit_count,
        poll_count=base.poll_count,
        duration_seconds=base.duration_seconds,
        should_skip_next=False,
        should_resume_next=False,
        retryable=False,
        reason=reason,
        error_message=base.error_message,
    )


def _planned_state_records(results: Sequence[Mapping[str, Any]], generated_at: str) -> list[SimulationStateRecord]:
    records: list[SimulationStateRecord] = []
    for result in results:
        status = _text(result.get("simulation_status"))
        if status.startswith("dry_run") or status.startswith("skipped") or status.startswith("poll_only"):
            records.append(state_record_from_result(result, seen_at_utc=generated_at))
    return records


def _count_runtime_result(result: Mapping[str, Any], counters: Counter[str]) -> None:
    classification = classify_existing_state(result)
    status = _text(result.get("simulation_status"))
    if classification == STATE_COMPLETED_SUCCESS:
        counters["completed_successes"] += 1
        if _text(result.get("alpha_id")):
            counters["completed_with_alpha_id"] += 1
        if _has_required_metrics(result):
            counters["alpha_details_fetched"] += 1
    elif classification == STATE_COMPLETED_MISSING_METRICS:
        counters["completed_missing_metrics"] += 1
        counters["alpha_details_missing"] += 1
        if _text(result.get("alpha_id")):
            counters["completed_with_alpha_id"] += 1
    elif classification == STATE_RUNTIME_TIMEOUT_WITH_PROGRESS_URL:
        counters["timeouts_with_progress_url"] += 1
    elif classification == STATE_FAILED_WITHOUT_PROGRESS_URL:
        counters["failures_without_progress_url"] += 1
    elif classification == STATE_PENDING_RUNNING_WITH_PROGRESS_URL:
        counters["resume_candidates"] += 1
        if status in {
            STATUS_STILL_RUNNING_WITH_PROGRESS_URL,
            STATUS_PENDING_RUNNING_WITH_PROGRESS_URL,
            STATUS_POLL_LATER_PENDING,
            STATUS_POLL_LATER_RUNNING,
            STATUS_POLL_ONCE_PENDING,
            STATUS_POLL_ONCE_RUNNING,
            STATUS_POLL_ONCE_INCOMPLETE,
            "poll_once_api_error",
        }:
            counters["still_running"] += 1
    elif classification in {STATE_NOT_SIMULATED, STATE_SKIPPED_MAX_BATCH}:
        counters["not_simulated"] += 1


def _count_submit_result(result: Mapping[str, Any], counters: Counter[str]) -> None:
    status = _text(result.get("simulation_status"))
    error_type = _text(result.get("error_type"))
    if result.get("simulation_url"):
        counters["submit_successes_with_progress_url"] += 1
    if status == STATUS_SUBMIT_TIMEOUT_WITHOUT_PROGRESS_URL:
        counters["submit_timeouts"] += 1
        if error_type == STATUS_API_SUBMIT_HARD_TIMEOUT:
            counters["submit_hard_timeouts"] += 1
        counters["submit_failures_without_progress_url"] += 1
    elif status == STATUS_SUBMIT_FAILED_WITHOUT_PROGRESS_URL:
        counters["submit_failures_without_progress_url"] += 1
    elif status == STATUS_INTERRUPTED_WITH_PROGRESS_URL:
        counters["interrupted_after_submit"] += 1
        counters["interrupted_after_checkpoint"] += 1
    elif status == STATUS_INTERRUPTED_BEFORE_PROGRESS_URL:
        counters["interrupted_before_progress_url"] += 1
    if status in {STATUS_SUBMITTED_PENDING_MONITOR, "submitted_pending_poll"}:
        counters["submitted_pending"] += 1


def _is_submit_hard_timeout_result(result: Mapping[str, Any]) -> bool:
    return (
        _text(result.get("simulation_status")) == STATUS_SUBMIT_TIMEOUT_WITHOUT_PROGRESS_URL
        and _text(result.get("error_type")) == STATUS_API_SUBMIT_HARD_TIMEOUT
    )


def _stop_reason_from_results(results: Sequence[Mapping[str, Any]]) -> str:
    for row in reversed(results):
        status = _text(row.get("simulation_status"))
        if status in {STATUS_INTERRUPTED_WITH_PROGRESS_URL, STATUS_INTERRUPTED_BEFORE_PROGRESS_URL}:
            return status
    return ""


def _summary(
    *,
    generated_at: str,
    mode: str,
    queue_status: Mapping[str, Any],
    policy_status: Mapping[str, Any],
    input_queue_rows: int,
    considered_queue_rows: int,
    existing_result_rows: int,
    counters: Counter[str],
    blocked_reasons: Counter[str],
    duplicate_queue_ids: Sequence[tuple[str, int]],
    planned_submit_queue_ids: Sequence[str],
    planned_poll_queue_ids: Sequence[str],
    poll_mode: str,
    poll_attempts_per_url: int,
    poll_max_seconds: int,
    poll_sleep_seconds: int,
    submit_timeout_seconds: int | None = None,
    submit_cooldown_seconds: int = 0,
    continue_on_submit_timeout: bool = False,
    submit_success_queue_ids: Sequence[str] = (),
    submit_timeout_queue_ids: Sequence[str] = (),
    skipped_existing_success_queue_ids: Sequence[str] = (),
    poll_failed_blocked_queue_ids: Sequence[str] = (),
    skipped_limit_queue_ids: Sequence[str] = (),
    fetch_missing_alpha_details_queue_ids: Sequence[str] = (),
    fetch_missing_alpha_details_alpha_ids: Sequence[str] = (),
    blocked_candidates: Sequence[Mapping[str, str]] = (),
    stop_reason: str = "",
    provenance_guard: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    provenance_guard = provenance_guard or {}
    duplicate_rows = [{"queue_id": queue_id, "count": count} for queue_id, count in duplicate_queue_ids]
    duplicate_count = sum(max(0, count - 1) for _, count in duplicate_queue_ids)
    planned_new = counters.get("planned_new_submissions", 0)
    actual_new = counters.get("new_submissions", 0)
    new_submissions = actual_new if mode != "dry_run" else planned_new
    remaining_unprocessed = max(
        0,
        considered_queue_rows
        - len(planned_submit_queue_ids)
        - len(planned_poll_queue_ids)
        - len(skipped_existing_success_queue_ids)
        - len(poll_failed_blocked_queue_ids)
        - len(skipped_limit_queue_ids)
        - len(fetch_missing_alpha_details_queue_ids)
        - duplicate_count
        - counters.get("skipped_failed_invalid_expression", 0),
    )
    return {
        "generated_at_utc": generated_at,
        "mode": mode,
        "input_queue_rows": input_queue_rows,
        "considered_queue_rows": considered_queue_rows,
        "existing_result_rows_loaded": existing_result_rows,
        "skipped_existing_successes": counters.get("skipped_existing_successes", 0),
        "trusted_result_index_loaded": bool(provenance_guard.get("trusted_result_index_loaded")),
        "collision_quarantine_loaded": bool(provenance_guard.get("collision_quarantine_loaded")),
        "provenance_existing_success_guard_enabled": bool(provenance_guard.get("enabled")),
        "existing_success_candidates_considered": counters.get("existing_success_candidates_considered", 0),
        "existing_success_trusted_skips": counters.get("existing_success_trusted_skips", 0),
        "existing_success_untrusted_blocked_skips": counters.get("existing_success_untrusted_blocked_skips", 0),
        "existing_success_quarantine_blocked_skips": counters.get("existing_success_quarantine_blocked_skips", 0),
        "existing_pending_running_progress_url_rows": counters.get("existing_pending_running_progress_url_rows", 0),
        "skipped_existing_pending_running_progress_url": counters.get("skipped_existing_pending_running_progress_url", 0),
        "resume_candidates": counters.get("resume_candidates", 0),
        "new_submissions": new_submissions,
        "actual_new_submissions": actual_new,
        "planned_new_submissions": planned_new,
        "planned_submit_queue_ids": list(planned_submit_queue_ids),
        "planned_poll_attempts": len(planned_poll_queue_ids) if mode == "dry_run" else 0,
        "planned_poll_queue_ids": list(planned_poll_queue_ids),
        "skipped_existing_success_queue_ids": list(skipped_existing_success_queue_ids),
        "poll_candidates_queue_ids": list(planned_poll_queue_ids),
        "poll_failed_blocked_queue_ids": list(poll_failed_blocked_queue_ids),
        "skipped_limit_queue_ids": list(skipped_limit_queue_ids),
        "fetch_missing_alpha_details_candidates": list(fetch_missing_alpha_details_queue_ids),
        "fetch_missing_alpha_details_alpha_ids": list(fetch_missing_alpha_details_alpha_ids),
        "planned_fetch_missing_alpha_details_queue_ids": list(fetch_missing_alpha_details_queue_ids),
        "planned_fetch_missing_alpha_details_alpha_ids": list(fetch_missing_alpha_details_alpha_ids),
        "next_eligible_submit_candidates": list(planned_submit_queue_ids),
        "blocked_candidates": [dict(item) for item in blocked_candidates],
        "remaining_unprocessed_candidates_count": remaining_unprocessed,
        "poll_mode": poll_mode,
        "poll_attempts_per_url": poll_attempts_per_url,
        "poll_max_seconds": poll_max_seconds,
        "poll_sleep_seconds": poll_sleep_seconds,
        "submit_timeout_seconds": _submit_timeout_seconds(submit_timeout_seconds),
        "submit_cooldown_seconds": max(0, _positive_int(submit_cooldown_seconds, 0)),
        "continue_on_submit_timeout": bool(continue_on_submit_timeout),
        "planned_skipped_rows": counters.get("skipped", 0) if mode == "dry_run" else 0,
        "submit_attempts": counters.get("submit_attempts", 0),
        "submit_successes_with_progress_url": counters.get("submit_successes_with_progress_url", 0),
        "submit_timeouts": counters.get("submit_timeouts", 0),
        "submit_hard_timeouts": counters.get("submit_hard_timeouts", 0),
        "submit_failures_without_progress_url": counters.get("submit_failures_without_progress_url", 0),
        "submit_success_queue_ids": [queue_id for queue_id in submit_success_queue_ids if queue_id],
        "submit_timeout_queue_ids": [queue_id for queue_id in submit_timeout_queue_ids if queue_id],
        "interrupted_after_submit": counters.get("interrupted_after_submit", 0),
        "interrupted_after_checkpoint": counters.get("interrupted_after_checkpoint", 0),
        "interrupted_before_progress_url": counters.get("interrupted_before_progress_url", 0),
        "interrupted_during_cooldown": counters.get("interrupted_during_cooldown", 0),
        "checkpointed_progress_url_count": counters.get("checkpointed_progress_url_count", 0),
        "checkpointed_submit_lifecycle_count": counters.get("checkpointed_submit_lifecycle_count", 0),
        "poll_attempts": counters.get("poll_attempts", 0),
        "completed_successes": counters.get("completed_successes", 0),
        "completed_with_alpha_id": counters.get("completed_with_alpha_id", 0),
        "alpha_details_fetched_count": counters.get("alpha_details_fetched", 0),
        "alpha_details_missing_count": counters.get("alpha_details_missing", 0),
        "completed_missing_metrics_count": counters.get("completed_missing_metrics", 0),
        "detail_fetch_attempts": counters.get("fetch_missing_alpha_details_candidates", 0),
        "detail_fetch_successes": counters.get("alpha_details_fetched", 0),
        "detail_fetch_still_missing_metrics": counters.get("alpha_details_missing", 0),
        "skipped_resubmit_completed_alpha_rows": counters.get("skipped_resubmit_completed_alpha_rows", 0),
        "still_running": counters.get("still_running", 0),
        "timeouts_with_progress_url": counters.get("timeouts_with_progress_url", 0),
        "failures_without_progress_url": counters.get("failures_without_progress_url", 0),
        "not_simulated_rows": counters.get("not_simulated", 0),
        "planned": counters.get("planned", 0),
        "skipped": counters.get("skipped", 0),
        "duplicate_queue_ids_detected": duplicate_count + counters.get("duplicate_queue_ids_detected", 0),
        "duplicate_queue_ids": duplicate_rows,
        "blocked_reasons": dict(sorted(blocked_reasons.items())),
        "safety_refusals": dict(sorted((key, value) for key, value in blocked_reasons.items() if key.startswith("policy_") or key.endswith("_above_2") or key.endswith("_above_10"))),
        "input_file_status": {"queue": dict(queue_status), "policy": dict(policy_status)},
        "stop_reason": stop_reason,
        "auto_submit_allowed": False,
        "submitted_alpha": False,
        "submit_alpha_endpoint_called": False,
        "database_written": False,
        "next_recommended_command": _next_recommended_command(mode),
        "recommended_submit_only_command": _recommended_submit_only_command(),
        "recommended_poll_only_command": _recommended_poll_only_command(),
        "recommended_fetch_missing_alpha_details_command": _recommended_fetch_missing_alpha_details_command(),
        "recommended_bridge_command": _recommended_bridge_command(),
        "warning": "Submit Alpha remains disabled; this sidecar writes JSONL/Markdown only.",
    }


def _next_recommended_command(mode: str) -> str:
    if "poll_only" in mode:
        return _recommended_bridge_command()
    if "submit_only" in mode:
        return _recommended_poll_only_command()
    return _recommended_submit_only_command()


def _recommended_submit_only_command() -> str:
    return "\n".join(
        [
            "set PYTHONUNBUFFERED=1",
            "set WQ_SIM_MAX_WORKERS=1",
            "set WQ_BRAIN_MAX_CONCURRENT=1",
            "set WQ_SIM_POLL_INTERVAL=10",
            "set WQ_SIM_MAX_RUNTIME_SECONDS=600",
            "set WQ_SIM_STALE_PROGRESS_SECONDS=300",
            "set WQ_HTTP_TIMEOUT_SECONDS=60",
            "set WQ_SIM_PROGRESS_WARNING_EVERY=30",
            "",
            "python -u generation_two\\tools\\run_template_lab_simulation_stateful.py --queue generation_two\\memory\\template_lab_smoke_chunks\\template_lab_smoke_chunk_0001.jsonl --policy generation_two\\memory\\template_lab_controlled_simulation_policy.json --existing-results-glob generation_two/memory/template_lab_simulation_results/template_lab_*.jsonl --out generation_two\\memory\\template_lab_simulation_results\\template_lab_submit_only_results_chunk_0001.jsonl --summary-out generation_two\\reports\\template_lab_submit_only_summary_chunk_0001.md --max-items 5 --max-submit 2 --execute --submit-only --submit-cooldown-seconds 0 --skip-existing-success --resume-existing --verbose",
        ]
    )


def _recommended_poll_only_command() -> str:
    return "python -u generation_two\\tools\\run_template_lab_simulation_stateful.py --queue generation_two\\memory\\template_lab_smoke_chunks\\template_lab_smoke_chunk_0001.jsonl --policy generation_two\\memory\\template_lab_controlled_simulation_policy.json --existing-results-glob generation_two/memory/template_lab_simulation_results/template_lab_*.jsonl --out generation_two\\memory\\template_lab_simulation_results\\template_lab_poll_only_results_chunk_0001.jsonl --summary-out generation_two\\reports\\template_lab_poll_only_summary_chunk_0001.md --max-items 5 --max-poll 5 --execute --poll-only --resume-existing --skip-existing-success --verbose"


def _recommended_fetch_missing_alpha_details_command() -> str:
    return "python -u generation_two\\tools\\run_template_lab_simulation_stateful.py --queue generation_two\\memory\\template_lab_smoke_chunks\\template_lab_smoke_chunk_0001.jsonl --policy generation_two\\memory\\template_lab_controlled_simulation_policy.json --existing-results-glob generation_two/memory/template_lab_simulation_results/template_lab_*.jsonl --out generation_two\\memory\\template_lab_simulation_results\\template_lab_fetch_missing_alpha_details_results_chunk_0001.jsonl --summary-out generation_two\\reports\\template_lab_fetch_missing_alpha_details_summary_chunk_0001.md --max-items 5 --max-poll 5 --execute --fetch-missing-alpha-details --skip-existing-success --verbose"


def _recommended_bridge_command() -> str:
    return "python generation_two\\tools\\build_template_lab_result_bridge.py --results-glob generation_two/memory/template_lab_simulation_results/template_lab_poll_only_results_chunk_0001.jsonl --run-quality-gate --run-template-feedback --verbose"


def _limit_queue_rows(rows: Sequence[dict[str, Any]], max_items: int | None) -> list[dict[str, Any]]:
    if max_items is None:
        return list(rows)
    return list(rows[: max(0, int(max_items))])


def _duplicate_queue_ids(rows: Sequence[Mapping[str, Any]]) -> list[tuple[str, int]]:
    counts = Counter(_text(row.get("queue_id")) for row in rows if _text(row.get("queue_id")))
    return sorted((queue_id, count) for queue_id, count in counts.items() if count > 1)


def _under_limit(current_count: int, limit: int | None) -> bool:
    if limit is None:
        return True
    return current_count < max(0, int(limit))


def _limit_or_fallback(limit: int | None, fallback: int | None) -> int | None:
    return limit if limit is not None else fallback


def _execution_mode(
    *,
    dry_run: bool,
    submit_only: bool,
    poll_only: bool,
    sync_monitor: bool,
    poll_once: bool,
    long_poll: bool,
    fetch_missing_alpha_details: bool = False,
) -> str:
    if dry_run and not (submit_only or poll_only or sync_monitor):
        return "dry_run_fetch_missing_alpha_details" if fetch_missing_alpha_details else "dry_run"
    prefix = "dry_run" if dry_run else "execute"
    if fetch_missing_alpha_details:
        return f"{prefix}_fetch_missing_alpha_details"
    if submit_only and poll_only:
        return f"{prefix}_submit_and_poll_split"
    if submit_only:
        return f"{prefix}_submit_only"
    if poll_only:
        return f"{prefix}_poll_only_{'long_poll' if long_poll else 'poll_once' if poll_once else 'bounded_poll'}"
    if sync_monitor:
        return f"{prefix}_sync_monitor"
    return f"{prefix}_sync_monitor_legacy"


def _is_invalid_failure(record: SimulationStateRecord) -> bool:
    if record.state_classification != STATE_FAILED_WITHOUT_PROGRESS_URL:
        return False
    text = f"{record.reason} {record.error_message}".lower()
    return any(marker in text for marker in INVALID_FAILURE_MARKERS)


def _load_existing_success_guard(
    *,
    trusted_result_index: str | Path | None,
    collision_quarantine: str | Path | None,
    disabled: bool,
) -> dict[str, Any]:
    trusted_payload = _read_json_mapping(trusted_result_index)
    quarantine_payload = _read_json_mapping(collision_quarantine)
    trusted_loaded = bool(trusted_payload)
    quarantine_loaded = bool(quarantine_payload)
    enabled = bool(not disabled and (trusted_loaded or quarantine_loaded))
    trusted_hashes = _expanded_hash_set(
        _list_values(trusted_payload.get("trusted_for_duplicate_exclusion"))
        + _list_values(trusted_payload.get("trusted_expression_hashes"))
    )
    return {
        "enabled": enabled,
        "disabled": bool(disabled),
        "trusted_result_index_loaded": trusted_loaded,
        "collision_quarantine_loaded": quarantine_loaded,
        "trusted_expression_hashes": trusted_hashes,
        "trusted_for_duplicate_exclusion": _expanded_hash_set(trusted_payload.get("trusted_for_duplicate_exclusion")),
        "untrusted_expression_hashes": _expanded_hash_set(trusted_payload.get("untrusted_expression_hashes")),
        "excluded_from_duplicate_exclusion": _expanded_hash_set(trusted_payload.get("excluded_from_duplicate_exclusion")),
        "contaminated_expression_hashes": _expanded_hash_set(quarantine_payload.get("contaminated_expression_hashes")),
        "contaminated_queue_ids": set(_list_values(quarantine_payload.get("contaminated_queue_ids")))
        | set(_list_values(trusted_payload.get("untrusted_queue_ids"))),
        "contaminated_result_rows": [dict(item) for item in _mapping_values(quarantine_payload.get("contaminated_result_rows"))],
    }


def _existing_success_guard_decision(
    row: Mapping[str, Any],
    existing: SimulationStateRecord,
    guard: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if not guard or not guard.get("enabled"):
        return {"allowed": True, "reason": "provenance_guard_unavailable"}

    candidate_hashes = _row_hash_aliases(row)
    existing_hashes = _record_hash_aliases(existing)
    all_hashes = candidate_hashes | existing_hashes
    candidate_queue_id = _text(row.get("queue_id"))
    existing_queue_id = _text(existing.queue_id)

    contaminated_queue_ids = set(guard.get("contaminated_queue_ids") or set())
    if existing_queue_id and existing_queue_id in contaminated_queue_ids:
        return {"allowed": False, "blocked_reason": "contaminated_queue_id"}
    if candidate_queue_id and candidate_queue_id in contaminated_queue_ids:
        return {"allowed": False, "blocked_reason": "contaminated_queue_id"}
    if _matches_quarantined_row(row, existing, guard):
        return {"allowed": False, "blocked_reason": "quarantine_match"}

    blocked_hashes = (
        set(guard.get("untrusted_expression_hashes") or set())
        | set(guard.get("excluded_from_duplicate_exclusion") or set())
        | set(guard.get("contaminated_expression_hashes") or set())
    )
    if all_hashes & blocked_hashes:
        return {"allowed": False, "blocked_reason": "untrusted_expression_hash"}

    candidate_expr = _normalized_guard_expression(row.get("expression") or row.get("proposed_variant_expression"))
    existing_expr = _normalized_guard_expression(existing.expression)
    if candidate_expr and existing_expr and candidate_expr != existing_expr and not (candidate_hashes & existing_hashes):
        return {"allowed": False, "blocked_reason": "expression_mismatch"}

    trusted_hashes = set(guard.get("trusted_expression_hashes") or set()) | set(guard.get("trusted_for_duplicate_exclusion") or set())
    if not (candidate_hashes & trusted_hashes):
        return {"allowed": False, "blocked_reason": "provenance_guard_untrusted"}
    if not existing.alpha_id and existing.state_classification not in {STATE_COMPLETED_SUCCESS, STATE_COMPLETED_QUALITY_REJECT}:
        return {"allowed": False, "blocked_reason": "provenance_guard_untrusted"}
    return {"allowed": True, "reason": "trusted_expression_hash"}


def _matches_quarantined_row(row: Mapping[str, Any], existing: SimulationStateRecord, guard: Mapping[str, Any]) -> bool:
    candidate_queue_id = _text(row.get("queue_id"))
    existing_queue_id = _text(existing.queue_id)
    candidate_id = _text(row.get("candidate_id"))
    alpha_id = _text(existing.alpha_id)
    hashes = _row_hash_aliases(row) | _record_hash_aliases(existing)
    for item in guard.get("contaminated_result_rows") or []:
        if not isinstance(item, Mapping):
            continue
        item_queue_id = _text(item.get("queue_id"))
        item_candidate_id = _text(item.get("candidate_id"))
        item_alpha_id = _text(item.get("alpha_id") or item.get("regular_alpha_id"))
        item_hashes = _hash_aliases(item.get("expression_hash"), item.get("expression") or item.get("expression_normalized"))
        if item_queue_id and item_queue_id in {candidate_queue_id, existing_queue_id}:
            return True
        if item_candidate_id and candidate_id and item_candidate_id == candidate_id:
            return True
        if item_alpha_id and alpha_id and item_alpha_id == alpha_id:
            return True
        if item_hashes and hashes and item_hashes & hashes:
            return True
    return False


def _row_hash_aliases(row: Mapping[str, Any]) -> set[str]:
    return _hash_aliases(row.get("expression_hash"), row.get("expression") or row.get("proposed_variant_expression"))


def _record_hash_aliases(record: SimulationStateRecord) -> set[str]:
    return _hash_aliases(record.expression_hash, record.expression)


def _hash_aliases(value: Any, expression: Any = "") -> set[str]:
    aliases = _expanded_hash_set([_text(value)])
    normalized_core = core_normalize_expression(expression)
    if normalized_core:
        aliases.add(core_expression_hash(normalized_core))
    normalized_provenance = provenance_normalize_expression(expression)
    if normalized_provenance:
        aliases.add(provenance_expression_hash(normalized_provenance))
    return {item for item in aliases if item}


def _expanded_hash_set(values: Any) -> set[str]:
    expanded: set[str] = set()
    for raw in _list_values(values):
        text = _text(raw)
        if not text:
            continue
        expanded.add(text)
        if text.startswith("expr_"):
            suffix = text[5:]
            if suffix:
                expanded.add(suffix)
        else:
            expanded.add(f"expr_{text}")
            if len(text) >= 20:
                expanded.add(f"expr_{text[:20]}")
    return expanded


def _normalized_guard_expression(value: Any) -> str:
    return provenance_normalize_expression(value) or core_normalize_expression(value)


def _read_json_mapping(path: str | Path | None) -> dict[str, Any]:
    if path in (None, ""):
        return {}
    source = Path(path)
    if not source.exists() or not source.is_file():
        return {}
    try:
        value = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def _list_values(value: Any) -> list[str]:
    if isinstance(value, (list, tuple, set)):
        return [_text(item) for item in value if _text(item)]
    text = _text(value)
    return [text] if text else []


def _mapping_values(value: Any) -> list[Mapping[str, Any]]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, Mapping)]


def _can_retry_failure(record: SimulationStateRecord, *, retry_failed: bool) -> bool:
    if retry_failed:
        return True
    text = f"{record.reason} {record.error_message}".lower()
    return any(marker in text for marker in PLATFORM_FAILURE_MARKERS) and not any(marker in text for marker in INVALID_FAILURE_MARKERS)


def _write_runtime_checkpoint(
    *,
    checkpoint_results_path: str | Path | None,
    checkpoint_state_path: str | Path | None,
    checkpoint_summary_path: str | Path | None = None,
    results: Sequence[Mapping[str, Any]],
    state_records: Sequence[SimulationStateRecord],
    summary: Mapping[str, Any] | None = None,
    verbose: bool,
) -> None:
    if checkpoint_results_path is not None:
        write_jsonl(checkpoint_results_path, results)
        if verbose:
            _console(f"Result checkpoint written path={checkpoint_results_path}")
    if checkpoint_state_path is not None:
        write_simulation_state(checkpoint_state_path, state_records)
        if verbose:
            _console(f"State checkpoint written path={checkpoint_state_path}")
    if checkpoint_summary_path is not None and summary is not None:
        write_text(checkpoint_summary_path, render_markdown_summary(summary))
        if verbose:
            _console(f"Summary checkpoint written path={checkpoint_summary_path}")


def _configure_submit_timeout(simulator: Any) -> None:
    timeout = _http_timeout_seconds()
    if hasattr(simulator, "http_timeout_seconds"):
        try:
            setattr(simulator, "http_timeout_seconds", timeout)
        except Exception:
            return


def _http_timeout_seconds(default: int = 60) -> int:
    return _positive_int(os.environ.get("WQ_HTTP_TIMEOUT_SECONDS"), default)


def _submit_timeout_seconds(value: int | None = None) -> int:
    if value is not None:
        return max(1, _positive_int(value, 60))
    return _http_timeout_seconds(60)


def _is_timeout_exception(exc: BaseException) -> bool:
    text = f"{type(exc).__name__} {exc}".lower()
    return "timeout" in text or "timed out" in text or "read timed out" in text


def _make_console_progress_callback(queue_id: str) -> Callable[[float, str, str], None]:
    def callback(progress_percent: float, message: str, api_status: str) -> None:
        _console(
            f"Monitor progress queue_id={queue_id} progress={progress_percent} "
            f"status={api_status} message={_text(message)[:120]}"
        )

    return callback


def _settings_payload(settings_payload: Mapping[str, Any] | None) -> dict[str, Any]:
    payload = dict(DEFAULT_QUEUE_SETTINGS)
    if isinstance(settings_payload, Mapping):
        payload.update({str(key): value for key, value in settings_payload.items() if value not in (None, "")})
    return payload


def _map_choice(value: Any, mapping: Mapping[str, str], default: str) -> str:
    for source, target in mapping.items():
        if _text(value).lower() == source.lower():
            return target
    return default


def _metric(result: Any, name: str) -> Any:
    value = getattr(result, name, None)
    return value


def _base_status(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "status": "unknown",
        "record_count": 0,
        "malformed_lines": 0,
        "skipped_lines": 0,
    }


def _numeric_gt(value: Any, limit: int) -> bool:
    try:
        return float(value) > limit
    except (TypeError, ValueError):
        return False


def _positive_int(value: Any, default: int) -> int:
    try:
        parsed = int(value)
        return parsed if parsed >= 0 else default
    except (TypeError, ValueError):
        return default


def _dedupe_ordered(values: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _console(message: str) -> None:
    print(f"[template-lab-stateful] {message}", flush=True)


def _json_safe(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


if __name__ == "__main__":
    raise SystemExit(main())
