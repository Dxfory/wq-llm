"""Sidecar state helpers for Template Lab simulation resume decisions.

This module is intentionally pure/offline except for JSONL state-file writes.
It does not call WorldQuant, read credentials, write databases, or import GUI
or runtime generation code.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime, timezone
import glob
import json
import os
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

try:
    from .alpha_hashing import expression_hash, normalize_expression, settings_hash
except ImportError:  # pragma: no cover
    from alpha_hashing import expression_hash, normalize_expression, settings_hash


STATE_COMPLETED_SUCCESS = "completed_success"
STATE_COMPLETED_QUALITY_REJECT = "completed_quality_reject"
STATE_COMPLETED_MISSING_METRICS = "completed_missing_metrics"
STATE_RUNTIME_TIMEOUT_WITH_PROGRESS_URL = "runtime_timeout_with_progress_url"
STATE_FAILED_WITHOUT_PROGRESS_URL = "failed_without_progress_url"
STATE_NOT_SIMULATED = "not_simulated"
STATE_SKIPPED_MAX_BATCH = "skipped_due_to_max_batch_size"
STATE_PENDING_RUNNING_WITH_PROGRESS_URL = "pending_or_running_with_progress_url"
STATE_UNKNOWN = "unknown"

STATUS_SUBMITTED_PENDING_MONITOR = "submitted_pending_monitor"
STATUS_STILL_RUNNING_WITH_PROGRESS_URL = "still_running_with_progress_url"
STATUS_PENDING_RUNNING_WITH_PROGRESS_URL = "pending_or_running_with_progress_url"
STATUS_POLL_LATER_PENDING = "poll_later_pending"
STATUS_POLL_LATER_RUNNING = "poll_later_running"
STATUS_POLL_LATER_COMPLETE = "poll_later_complete"
STATUS_POLL_LATER_FAILED = "poll_later_failed"
STATUS_POLL_ONCE_PENDING = "poll_once_pending"
STATUS_POLL_ONCE_RUNNING = "poll_once_running"
STATUS_POLL_ONCE_INCOMPLETE = "poll_once_incomplete"
STATUS_SUBMIT_ONLY_CHECKPOINTED = "submit_only_checkpointed"
STATUS_FAILED_WITHOUT_RETRY_PERMISSION = "failed_without_retry_permission"
STATUS_BLOCKED_BY_RETRY_POLICY = "blocked_by_retry_policy"
STATUS_NOT_ATTEMPTED_POLICY_BLOCKED = "not_attempted_policy_blocked"
STATUS_SKIPPED_RETRY_FAILED_WITHOUT_PERMISSION = "skipped_retry_failed_without_permission"
STATUS_INTERRUPTED_WITH_PROGRESS_URL = "interrupted_with_progress_url"
STATUS_INTERRUPTED_BEFORE_PROGRESS_URL = "interrupted_before_progress_url"
STATUS_SUBMIT_TIMEOUT_WITHOUT_PROGRESS_URL = "submit_timeout_without_progress_url"
STATUS_SUBMIT_FAILED_WITHOUT_PROGRESS_URL = "submit_failed_without_progress_url"
STATUS_API_SUBMIT_HARD_TIMEOUT = "api_submit_hard_timeout"

PENDING_WITH_PROGRESS_STATUSES = {
    STATUS_SUBMITTED_PENDING_MONITOR,
    STATUS_STILL_RUNNING_WITH_PROGRESS_URL,
    STATUS_PENDING_RUNNING_WITH_PROGRESS_URL,
    STATUS_POLL_LATER_PENDING,
    STATUS_POLL_LATER_RUNNING,
    STATUS_POLL_ONCE_PENDING,
    STATUS_POLL_ONCE_RUNNING,
    STATUS_POLL_ONCE_INCOMPLETE,
    STATUS_SUBMIT_ONLY_CHECKPOINTED,
    STATUS_INTERRUPTED_WITH_PROGRESS_URL,
    "submitted_progress_url_checkpoint",
    "skipped_existing_pending_running_progress_url",
    "submitted_pending_poll",
}

RETRYABLE_WITHOUT_PROGRESS_STATUSES = {
    STATUS_INTERRUPTED_BEFORE_PROGRESS_URL,
    STATUS_SUBMIT_TIMEOUT_WITHOUT_PROGRESS_URL,
    STATUS_SUBMIT_FAILED_WITHOUT_PROGRESS_URL,
    STATUS_API_SUBMIT_HARD_TIMEOUT,
}

POLICY_BLOCKED_STATUSES = {
    STATUS_FAILED_WITHOUT_RETRY_PERMISSION,
    STATUS_BLOCKED_BY_RETRY_POLICY,
    STATUS_NOT_ATTEMPTED_POLICY_BLOCKED,
    STATUS_SKIPPED_RETRY_FAILED_WITHOUT_PERMISSION,
}

POLL_FAILED_STATUSES = {
    STATUS_POLL_LATER_FAILED,
    "poll_once_failed",
    "poll_api_error",
    "poll_later_error",
    "poll_once_api_error",
}

STATE_PRECEDENCE = {
    STATE_UNKNOWN: 0,
    STATE_NOT_SIMULATED: 1,
    STATE_SKIPPED_MAX_BATCH: 2,
    STATE_FAILED_WITHOUT_PROGRESS_URL: 3,
    STATE_RUNTIME_TIMEOUT_WITH_PROGRESS_URL: 4,
    STATE_PENDING_RUNNING_WITH_PROGRESS_URL: 5,
    STATE_COMPLETED_MISSING_METRICS: 5,
    STATE_COMPLETED_QUALITY_REJECT: 6,
    STATE_COMPLETED_SUCCESS: 7,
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
class SimulationStateRecord:
    queue_id: str = ""
    candidate_id: str = ""
    template_id: str = ""
    expression: str = ""
    expression_hash: str = ""
    settings_hash: str = ""
    alpha_id: str = ""
    simulation_url: str = ""
    latest_status: str = ""
    state_classification: str = STATE_UNKNOWN
    source_file: str = ""
    first_seen_at_utc: str = ""
    last_seen_at_utc: str = ""
    submit_count: int = 0
    poll_count: int = 0
    duration_seconds: float | None = None
    should_skip_next: bool = False
    should_resume_next: bool = False
    should_fetch_alpha_details_next: bool = False
    fetch_missing_alpha_details_candidate: bool = False
    should_retry_submit_next: bool = False
    retryable: bool = False
    reason: str = ""
    error_message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_existing_simulation_results(
    patterns: str | Path | Sequence[str | Path] | None,
    *,
    loaded_at_utc: str | None = None,
    max_records: int | None = None,
) -> list[dict[str, Any]]:
    """Load existing JSONL simulation result rows from one or more globs."""

    if not patterns:
        return []
    if isinstance(patterns, (str, Path)):
        pattern_values: Sequence[str | Path] = [patterns]
    else:
        pattern_values = patterns

    rows: list[dict[str, Any]] = []
    seen_files: set[str] = set()
    for pattern in pattern_values:
        filenames = sorted(glob.glob(str(pattern)))
        if not filenames and Path(pattern).exists():
            filenames = [str(pattern)]
        for filename in filenames:
            if filename in seen_files:
                continue
            seen_files.add(filename)
            if _is_bridge_artifact_path(filename):
                continue
            path = Path(filename)
            if not path.exists() or not path.is_file():
                continue
            with path.open("r", encoding="utf-8", errors="replace") as handle:
                for line_number, line in enumerate(handle, start=1):
                    stripped = line.strip()
                    if not stripped:
                        continue
                    try:
                        payload = json.loads(stripped)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(payload, dict):
                        continue
                    payload.setdefault("_source_file", str(path))
                    payload.setdefault("_source_line", line_number)
                    if loaded_at_utc:
                        payload.setdefault("_loaded_at_utc", loaded_at_utc)
                    rows.append(payload)
                    if max_records is not None and len(rows) >= max_records:
                        return rows
    return rows


def build_simulation_state_index(
    records: Sequence[Mapping[str, Any] | SimulationStateRecord],
    *,
    queue_rows: Sequence[Mapping[str, Any]] | None = None,
    seen_at_utc: str | None = None,
) -> dict[str, SimulationStateRecord]:
    """Build an alias index from queue/candidate/template/expression identities."""

    canonical: dict[str, SimulationStateRecord] = {}
    aliases: dict[str, str] = {}

    for item in records:
        state = _coerce_state_record(item, seen_at_utc=seen_at_utc)
        _merge_into_alias_index(state, canonical, aliases)

    for row in queue_rows or []:
        state = _state_from_queue_row(row, seen_at_utc=seen_at_utc)
        _merge_into_alias_index(state, canonical, aliases)

    return {alias: canonical[canonical_key] for alias, canonical_key in sorted(aliases.items())}


def classify_existing_state(
    row_or_record: Mapping[str, Any] | SimulationStateRecord,
    state_index: Mapping[str, SimulationStateRecord] | None = None,
) -> str:
    """Classify a raw result row, state record, or queue row looked up in an index."""

    if state_index is not None:
        record = find_state_record(row_or_record, state_index)
        return record.state_classification if record else STATE_NOT_SIMULATED
    if isinstance(row_or_record, SimulationStateRecord):
        return row_or_record.state_classification or STATE_UNKNOWN
    return _classify_result_row(row_or_record)


def should_skip_queue_row(
    row: Mapping[str, Any],
    state_index: Mapping[str, SimulationStateRecord] | SimulationStateRecord | None,
    *,
    skip_existing_success: bool = True,
    retry_failed: bool = False,
) -> bool:
    """Return whether the row should avoid another submit attempt."""

    record = _resolve_record(row, state_index)
    if record is None:
        return False
    classification = record.state_classification
    if skip_existing_success and classification == STATE_COMPLETED_SUCCESS and record.alpha_id:
        return True
    if skip_existing_success and classification == STATE_COMPLETED_QUALITY_REJECT and record.alpha_id:
        return True
    if classification == STATE_COMPLETED_MISSING_METRICS and record.alpha_id:
        return True
    if classification == STATE_SKIPPED_MAX_BATCH:
        return False
    if classification == STATE_RUNTIME_TIMEOUT_WITH_PROGRESS_URL:
        return False
    if classification == STATE_PENDING_RUNNING_WITH_PROGRESS_URL:
        return False
    if classification == STATE_FAILED_WITHOUT_PROGRESS_URL:
        if retry_failed:
            return False
        return _failure_kind(record.error_message or record.reason) == "invalid_expression"
    return False


def should_resume_queue_row(
    row: Mapping[str, Any],
    state_index: Mapping[str, SimulationStateRecord] | SimulationStateRecord | None,
    *,
    resume_existing: bool = True,
    retry_poll_failed: bool = False,
) -> bool:
    """Return whether an existing progress URL should be polled before submit."""

    if not resume_existing:
        return False
    record = _resolve_record(row, state_index)
    if record is None or not record.simulation_url:
        return False
    if _is_poll_failed_record(record):
        return retry_poll_failed and bool(record.simulation_url)
    return record.state_classification in {
        STATE_RUNTIME_TIMEOUT_WITH_PROGRESS_URL,
        STATE_PENDING_RUNNING_WITH_PROGRESS_URL,
    }


def is_poll_failed_lifecycle_record(record: SimulationStateRecord | Mapping[str, Any] | None) -> bool:
    """Return whether a progress URL is in an explicit poll-failed lifecycle state."""

    if record is None:
        return False
    state = _coerce_state_record(record)
    return _is_poll_failed_record(state)


def merge_state_records(*records: SimulationStateRecord | Mapping[str, Any] | Sequence[SimulationStateRecord | Mapping[str, Any]]) -> SimulationStateRecord:
    """Merge state records deterministically, keeping the most useful state."""

    flattened: list[SimulationStateRecord] = []
    for item in records:
        if isinstance(item, Sequence) and not isinstance(item, (str, bytes, bytearray, Mapping, SimulationStateRecord)):
            flattened.extend(_coerce_state_record(value) for value in item)
        else:
            flattened.append(_coerce_state_record(item))
    if not flattened:
        return SimulationStateRecord()

    best = _select_best_state_record(flattened)
    first_seen = min(_non_empty(record.first_seen_at_utc for record in flattened) or [""])
    last_seen = max(_non_empty(record.last_seen_at_utc for record in flattened) or [""])
    source_files = sorted(set(_split_sources(record.source_file) for record in flattened for _ in [None]))
    merged_source = ";".join(source for source in source_files if source)
    submit_count = sum(max(0, int(record.submit_count or 0)) for record in flattened)
    poll_count = sum(max(0, int(record.poll_count or 0)) for record in flattened)
    duration = _latest_duration(flattened)
    compatible = _compatible_records_for_best(best, flattened)
    alpha_id = _first_non_empty(record.alpha_id for record in sorted(compatible, key=lambda item: item.last_seen_at_utc, reverse=True))
    simulation_url = _first_non_empty(record.simulation_url for record in sorted(compatible, key=lambda item: item.last_seen_at_utc, reverse=True))
    latest_status = _first_non_empty(record.latest_status for record in sorted(compatible, key=lambda item: item.last_seen_at_utc, reverse=True))
    error_message = _first_non_empty(record.error_message for record in sorted(compatible, key=lambda item: item.last_seen_at_utc, reverse=True))
    reason = _merge_reason(best, error_message)
    should_skip = best.state_classification in {STATE_COMPLETED_SUCCESS, STATE_COMPLETED_QUALITY_REJECT} and bool(alpha_id)
    should_resume = best.state_classification in {STATE_RUNTIME_TIMEOUT_WITH_PROGRESS_URL, STATE_PENDING_RUNNING_WITH_PROGRESS_URL} and bool(simulation_url)
    should_fetch = best.state_classification == STATE_COMPLETED_MISSING_METRICS and bool(alpha_id)
    retryable = _state_retryable(best.state_classification, error_message or best.reason, simulation_url)

    return SimulationStateRecord(
        queue_id=_first_non_empty(record.queue_id for record in flattened),
        candidate_id=_first_non_empty(record.candidate_id for record in flattened),
        template_id=_first_non_empty(record.template_id for record in flattened),
        expression=_first_non_empty(record.expression for record in flattened),
        expression_hash=_first_non_empty(record.expression_hash for record in flattened),
        settings_hash=_first_non_empty(record.settings_hash for record in flattened),
        alpha_id=alpha_id,
        simulation_url=simulation_url,
        latest_status=latest_status,
        state_classification=best.state_classification,
        source_file=merged_source,
        first_seen_at_utc=first_seen,
        last_seen_at_utc=last_seen,
        submit_count=submit_count,
        poll_count=poll_count,
        duration_seconds=duration,
        should_skip_next=should_skip,
        should_resume_next=should_resume,
        should_fetch_alpha_details_next=should_fetch,
        fetch_missing_alpha_details_candidate=should_fetch,
        should_retry_submit_next=False,
        retryable=retryable,
        reason=reason,
        error_message=error_message,
    )


def write_simulation_state(
    path: str | Path,
    records_or_index: Sequence[SimulationStateRecord | Mapping[str, Any]] | Mapping[str, SimulationStateRecord],
) -> Path:
    """Write deduplicated simulation state records as deterministic JSONL."""

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    records = unique_state_records(records_or_index)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_text(
        "".join(json.dumps(_json_safe(record.to_dict()), sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
        newline="\n",
    )
    os.replace(tmp_path, out_path)
    return out_path


def _record_merge_rank(record: SimulationStateRecord) -> float:
    return float(STATE_PRECEDENCE.get(record.state_classification, 0))


def _select_best_state_record(records: Sequence[SimulationStateRecord]) -> SimulationStateRecord:
    pending_records = [
        record
        for record in records
        if record.state_classification == STATE_PENDING_RUNNING_WITH_PROGRESS_URL
        and record.simulation_url
        and not record.alpha_id
    ]
    skip_records = [
        record
        for record in records
        if record.state_classification == STATE_COMPLETED_SUCCESS
        and record.alpha_id
        and _is_existing_success_skip_record(record)
    ]
    for pending in sorted(pending_records, key=lambda item: item.last_seen_at_utc, reverse=True):
        if any(skip.simulation_url and skip.simulation_url != pending.simulation_url for skip in skip_records):
            return pending
    return max(records, key=lambda record: (_record_merge_rank(record), record.last_seen_at_utc, record.alpha_id))


def _compatible_records_for_best(
    best: SimulationStateRecord,
    records: Sequence[SimulationStateRecord],
) -> list[SimulationStateRecord]:
    if best.state_classification == STATE_PENDING_RUNNING_WITH_PROGRESS_URL and best.simulation_url and not best.alpha_id:
        return [
            record
            for record in records
            if record.simulation_url == best.simulation_url
            or (record.state_classification == STATE_PENDING_RUNNING_WITH_PROGRESS_URL and not record.alpha_id)
        ]
    return list(records)


def _is_existing_success_skip_record(record: SimulationStateRecord) -> bool:
    status = _text(record.latest_status).lower()
    error = _text(record.error_message).lower()
    return status in {"skipped_existing_success", "skipped_existing_success_with_metrics"} or error == "existing_completed_success_with_alpha_id"


def unique_state_records(
    records_or_index: Sequence[SimulationStateRecord | Mapping[str, Any]] | Mapping[str, SimulationStateRecord],
) -> list[SimulationStateRecord]:
    """Return deduplicated records sorted by stable identity."""

    values: Iterable[SimulationStateRecord | Mapping[str, Any]]
    if isinstance(records_or_index, Mapping):
        values = records_or_index.values()
    else:
        values = records_or_index
    buckets: dict[str, SimulationStateRecord] = {}
    for value in values:
        record = _coerce_state_record(value)
        key = _record_dedup_key(record)
        current = buckets.get(key)
        buckets[key] = merge_state_records(current, record) if current else record
    return sorted(buckets.values(), key=_record_sort_key)


def find_state_record(
    row_or_record: Mapping[str, Any] | SimulationStateRecord,
    state_index: Mapping[str, SimulationStateRecord],
) -> SimulationStateRecord | None:
    state = row_or_record if isinstance(row_or_record, SimulationStateRecord) else _state_from_mapping(row_or_record)
    for key in _identity_keys(state):
        record = state_index.get(key)
        if record is not None:
            return record
    return None


def state_record_from_result(
    row: Mapping[str, Any],
    *,
    seen_at_utc: str | None = None,
) -> SimulationStateRecord:
    return _state_from_mapping(row, seen_at_utc=seen_at_utc)


def _merge_into_alias_index(
    state: SimulationStateRecord,
    canonical: dict[str, SimulationStateRecord],
    aliases: dict[str, str],
) -> None:
    keys = _identity_keys(state)
    if not keys:
        keys = [_record_dedup_key(state)]
    canonical_key = next((aliases[key] for key in keys if key in aliases), keys[0])
    current = canonical.get(canonical_key)
    merged = merge_state_records(current, state) if current else state
    canonical[canonical_key] = merged
    for key in set(keys + _identity_keys(merged)):
        aliases[key] = canonical_key


def _coerce_state_record(value: SimulationStateRecord | Mapping[str, Any] | None, *, seen_at_utc: str | None = None) -> SimulationStateRecord:
    if value is None:
        return SimulationStateRecord()
    if isinstance(value, SimulationStateRecord):
        return value
    return _state_from_mapping(value, seen_at_utc=seen_at_utc)


def _state_from_queue_row(row: Mapping[str, Any], *, seen_at_utc: str | None = None) -> SimulationStateRecord:
    base = _state_from_mapping(row, seen_at_utc=seen_at_utc)
    return SimulationStateRecord(
        queue_id=base.queue_id,
        candidate_id=base.candidate_id,
        template_id=base.template_id,
        expression=base.expression,
        expression_hash=base.expression_hash,
        settings_hash=base.settings_hash,
        alpha_id="",
        simulation_url="",
        latest_status=_text(row.get("status")) or STATE_NOT_SIMULATED,
        state_classification=STATE_NOT_SIMULATED,
        source_file=_text(row.get("_source_file")),
        first_seen_at_utc=base.first_seen_at_utc,
        last_seen_at_utc=base.last_seen_at_utc,
        submit_count=0,
        poll_count=0,
        duration_seconds=None,
        should_skip_next=False,
        should_resume_next=False,
        should_fetch_alpha_details_next=False,
        fetch_missing_alpha_details_candidate=False,
        should_retry_submit_next=False,
        retryable=False,
        reason="queue_row_not_simulated",
        error_message="",
    )


def _state_from_mapping(row: Mapping[str, Any], *, seen_at_utc: str | None = None) -> SimulationStateRecord:
    expression = _text(row.get("expression") or row.get("proposed_variant_expression"))
    normalized = normalize_expression(expression)
    expr_hash = _text(row.get("expression_hash")) or expression_hash(normalized)
    set_hash = _text(row.get("settings_hash")) or settings_hash(_settings_from_row(row))
    simulation_url = _simulation_url(row)
    classification = _classify_result_row(row)
    seen_at = _seen_at(row, seen_at_utc)
    latest_status = _text(row.get("simulation_status") or row.get("latest_status") or row.get("status"))
    error_message = _text(row.get("error_message") or row.get("error") or row.get("message"))
    reason = _reason_for_row(row, classification, error_message)
    alpha_id = _text(row.get("alpha_id") or row.get("regular_alpha_id"))
    return SimulationStateRecord(
        queue_id=_text(row.get("queue_id")),
        candidate_id=_text(row.get("candidate_id")),
        template_id=_text(row.get("template_id")),
        expression=expression,
        expression_hash=expr_hash,
        settings_hash=set_hash,
        alpha_id=alpha_id,
        simulation_url=simulation_url,
        latest_status=latest_status,
        state_classification=classification,
        source_file=_text(row.get("_source_file") or row.get("source_file")),
        first_seen_at_utc=_text(row.get("first_seen_at_utc")) or seen_at,
        last_seen_at_utc=_text(row.get("last_seen_at_utc")) or seen_at,
        submit_count=_submit_count(row, classification, simulation_url),
        poll_count=_poll_count(row),
        duration_seconds=_duration(row),
        should_skip_next=classification in {STATE_COMPLETED_SUCCESS, STATE_COMPLETED_QUALITY_REJECT} and bool(alpha_id),
        should_resume_next=classification in {STATE_RUNTIME_TIMEOUT_WITH_PROGRESS_URL, STATE_PENDING_RUNNING_WITH_PROGRESS_URL} and bool(simulation_url),
        should_fetch_alpha_details_next=classification == STATE_COMPLETED_MISSING_METRICS and bool(alpha_id),
        fetch_missing_alpha_details_candidate=classification == STATE_COMPLETED_MISSING_METRICS and bool(alpha_id),
        should_retry_submit_next=False,
        retryable=_row_retryable(row, classification, error_message, simulation_url),
        reason=reason,
        error_message=error_message,
    )


def _classify_result_row(row: Mapping[str, Any]) -> str:
    explicit_classification = _text(row.get("state_classification"))
    if explicit_classification in STATE_PRECEDENCE:
        return explicit_classification
    status = _text(row.get("simulation_status") or row.get("latest_status") or row.get("status")).lower()
    error = _text(row.get("error_message") or row.get("error") or row.get("message")).lower()
    raw = row.get("raw_result_summary") if isinstance(row.get("raw_result_summary"), Mapping) else {}
    raw_classification = _text(raw.get("state_classification")).lower()
    raw_success = raw.get("success") is True
    alpha_id = _text(row.get("alpha_id") or row.get("regular_alpha_id"))
    simulation_url = _simulation_url(row)
    quality_decision = _text(row.get("gate_decision") or row.get("quality_decision") or row.get("normalized_status")).lower()

    if alpha_id and (status == "skipped_existing_success" or error == "existing_completed_success_with_alpha_id"):
        return STATE_COMPLETED_SUCCESS
    if status == STATUS_POLL_LATER_COMPLETE and alpha_id:
        return STATE_COMPLETED_SUCCESS if _has_required_metrics(row) else STATE_COMPLETED_MISSING_METRICS
    if alpha_id and status in {"simulation_completed_missing_metrics", "completed_missing_metrics"}:
        return STATE_COMPLETED_MISSING_METRICS
    if simulation_url and status in POLL_FAILED_STATUSES:
        return STATE_FAILED_WITHOUT_PROGRESS_URL
    if simulation_url and (status in PENDING_WITH_PROGRESS_STATUSES or error == "submit_only_checkpointed_progress_url"):
        return STATE_PENDING_RUNNING_WITH_PROGRESS_URL
    if simulation_url and raw_classification == STATE_PENDING_RUNNING_WITH_PROGRESS_URL:
        return STATE_PENDING_RUNNING_WITH_PROGRESS_URL
    if _is_derived_non_submitted_retry_policy(row, status, error, raw, alpha_id, simulation_url):
        return STATE_NOT_SIMULATED
    if status in POLICY_BLOCKED_STATUSES:
        return STATE_FAILED_WITHOUT_PROGRESS_URL
    if status in RETRYABLE_WITHOUT_PROGRESS_STATUSES:
        return STATE_FAILED_WITHOUT_PROGRESS_URL
    if "not_selected_due_to_max_batch_size" in error or status == "skipped_max_batch_size":
        return STATE_SKIPPED_MAX_BATCH
    if status in {"dry_run_planned", "not_simulated", "pending_simulation", "skipped_after_stop", "skipped_duplicate_queue_id", "skipped_limit", "poll_only_no_progress_url"}:
        return STATE_NOT_SIMULATED
    if alpha_id and quality_decision in {"quality_reject", "reject", "rejected"}:
        return STATE_COMPLETED_QUALITY_REJECT
    if alpha_id and (raw_success or status in {"simulation_succeeded", "success", "completed", "complete"} or "succeeded" in status):
        return STATE_COMPLETED_SUCCESS if _has_required_metrics(row) else STATE_COMPLETED_MISSING_METRICS
    if simulation_url and _has_timeout(status, error, raw):
        return STATE_RUNTIME_TIMEOUT_WITH_PROGRESS_URL
    if simulation_url and _is_pending_or_running(status, error, raw):
        return STATE_PENDING_RUNNING_WITH_PROGRESS_URL
    if "failed" in status or "error" in status or error:
        return STATE_FAILED_WITHOUT_PROGRESS_URL
    if not status and not alpha_id and not simulation_url:
        return STATE_NOT_SIMULATED
    return STATE_UNKNOWN


def _resolve_record(
    row: Mapping[str, Any],
    state_index: Mapping[str, SimulationStateRecord] | SimulationStateRecord | None,
) -> SimulationStateRecord | None:
    if state_index is None:
        return None
    if isinstance(state_index, SimulationStateRecord):
        return state_index
    return find_state_record(row, state_index)


def _settings_from_row(row: Mapping[str, Any]) -> Mapping[str, Any] | None:
    settings = row.get("settings")
    if isinstance(settings, Mapping):
        return settings
    inline: dict[str, Any] = {}
    for key in (
        "region",
        "universe",
        "delay",
        "neutralization",
        "decay",
        "truncation",
        "pasteurization",
        "nan_handling",
        "unit_handling",
        "language",
        "instrument_type",
        "nanHandling",
        "unitHandling",
        "instrumentType",
    ):
        if key in row:
            inline[key] = row.get(key)
    return inline or None


def _identity_keys(record: SimulationStateRecord) -> list[str]:
    keys: list[str] = []
    if record.queue_id:
        keys.append(f"queue_id:{record.queue_id}")
        if record.candidate_id:
            keys.append(f"candidate_id:{record.candidate_id}")
        return keys
    if record.candidate_id:
        keys.append(f"candidate_id:{record.candidate_id}")
    if record.template_id:
        keys.append(f"template_id:{record.template_id}|expr:{record.expression_hash}|settings:{record.settings_hash}")
    if record.expression_hash or record.settings_hash:
        keys.append(f"expr_settings:{record.expression_hash}|{record.settings_hash}")
    if record.alpha_id:
        keys.append(f"alpha_id:{record.alpha_id}")
    if record.simulation_url:
        keys.append(f"simulation_url:{record.simulation_url}")
    return keys


def _record_dedup_key(record: SimulationStateRecord) -> str:
    for prefix, value in (
        ("queue_id", record.queue_id),
        ("candidate_id", record.candidate_id),
        ("alpha_id", record.alpha_id),
        ("simulation_url", record.simulation_url),
    ):
        if value:
            return f"{prefix}:{value}"
    return f"expr_settings:{record.expression_hash}|{record.settings_hash}|{record.expression}"


def _record_sort_key(record: SimulationStateRecord) -> tuple[str, str, str, str, str]:
    return (record.queue_id, record.candidate_id, record.template_id, record.expression_hash, record.simulation_url)


def _simulation_url(row: Mapping[str, Any]) -> str:
    raw = row.get("raw_result_summary") if isinstance(row.get("raw_result_summary"), Mapping) else {}
    return _text(row.get("simulation_url") or row.get("progress_url") or raw.get("progress_url"))


def _has_timeout(status: str, error: str, raw: Mapping[str, Any]) -> bool:
    classification = _text(raw.get("error_classification")).lower()
    return (
        "timeout" in status
        or "timeout" in error
        or "stale" in error
        or "simulation_runtime_timeout" in classification
        or raw.get("stale_progress_warning") is True
    )


def _is_pending_or_running(status: str, error: str, raw: Mapping[str, Any]) -> bool:
    text = " ".join([status, error, json.dumps(raw, sort_keys=True, default=str).lower()])
    return any(marker in text for marker in ("pending", "running", "progress", "submitted", "poll"))


def _has_required_metrics(row: Mapping[str, Any]) -> bool:
    return all(_float_or_none(row.get(key)) is not None for key in ("sharpe", "fitness", "returns", "turnover", "drawdown"))


def _reason_for_row(row: Mapping[str, Any], classification: str, error_message: str) -> str:
    status = _text(row.get("simulation_status") or row.get("latest_status") or row.get("status")).lower()
    error_type = _text(row.get("error_type")).lower()
    if classification == STATE_COMPLETED_SUCCESS:
        return "completed_success_with_alpha_id"
    if classification == STATE_COMPLETED_QUALITY_REJECT:
        return "completed_but_quality_rejected"
    if classification == STATE_COMPLETED_MISSING_METRICS:
        return "alpha_details_missing"
    if classification == STATE_RUNTIME_TIMEOUT_WITH_PROGRESS_URL:
        return "timeout_has_progress_url_resume_before_resubmit"
    if classification == STATE_PENDING_RUNNING_WITH_PROGRESS_URL:
        if status == STATUS_INTERRUPTED_WITH_PROGRESS_URL or error_type == "user_interrupt_after_submit":
            return "user_interrupt_after_submit"
        if status == STATUS_SUBMITTED_PENDING_MONITOR:
            return STATUS_SUBMITTED_PENDING_MONITOR
        if status in {STATUS_STILL_RUNNING_WITH_PROGRESS_URL, STATUS_PENDING_RUNNING_WITH_PROGRESS_URL}:
            return status
        if status in {
            STATUS_POLL_LATER_PENDING,
            STATUS_POLL_LATER_RUNNING,
            STATUS_POLL_LATER_FAILED,
            STATUS_POLL_ONCE_PENDING,
            STATUS_POLL_ONCE_RUNNING,
            STATUS_POLL_ONCE_INCOMPLETE,
            "poll_once_api_error",
            "poll_api_error",
            "poll_later_error",
            STATUS_SUBMIT_ONLY_CHECKPOINTED,
        }:
            return status
        return "pending_or_running_has_progress_url"
    if classification == STATE_SKIPPED_MAX_BATCH:
        return "skipped_due_to_max_batch_size_can_submit_later"
    if classification == STATE_FAILED_WITHOUT_PROGRESS_URL:
        if status in POLL_FAILED_STATUSES or error_type in POLL_FAILED_STATUSES:
            return status or error_type or STATUS_POLL_LATER_FAILED
        if status in POLICY_BLOCKED_STATUSES:
            return status
        if status == STATUS_INTERRUPTED_BEFORE_PROGRESS_URL or error_type == "user_interrupt_before_submit_confirmed":
            return "user_interrupt_before_submit_confirmed"
        if error_type == STATUS_API_SUBMIT_HARD_TIMEOUT or status == STATUS_API_SUBMIT_HARD_TIMEOUT:
            return STATUS_API_SUBMIT_HARD_TIMEOUT
        if status == STATUS_SUBMIT_TIMEOUT_WITHOUT_PROGRESS_URL or error_type == "api_submit_timeout":
            return "api_submit_timeout"
        if status == STATUS_SUBMIT_FAILED_WITHOUT_PROGRESS_URL:
            return error_type or STATUS_SUBMIT_FAILED_WITHOUT_PROGRESS_URL
        kind = _failure_kind(error_message)
        return f"{kind}_without_progress_url"
    if classification == STATE_NOT_SIMULATED:
        if status in {"poll_only_no_progress_url", "not_selected_due_to_max_batch_size"}:
            return "not_submitted_due_to_limit"
        if "poll_only_requires_existing_progress_url" in error_message.lower():
            return "not_submitted_due_to_limit"
        return "not_simulated"
    return "unknown_state"


def _merge_reason(best: SimulationStateRecord, error_message: str) -> str:
    if best.reason:
        return best.reason
    return _reason_for_row(best.to_dict(), best.state_classification, error_message)


def _failure_kind(message: str) -> str:
    lower = _text(message).lower()
    if any(marker in lower for marker in INVALID_FAILURE_MARKERS):
        return "invalid_expression"
    if any(marker in lower for marker in PLATFORM_FAILURE_MARKERS):
        return "platform_or_api_failure"
    return "failed"


def _is_poll_failed_record(record: SimulationStateRecord) -> bool:
    text = f"{record.latest_status} {record.reason} {record.error_message}".lower()
    return any(status in text for status in POLL_FAILED_STATUSES)


def _is_bridge_artifact_path(filename: str | Path) -> bool:
    name = Path(filename).name.lower()
    return any(
        marker in name
        for marker in (
            "template_lab_normalized_results",
            "template_lab_quality_gate_input",
            "template_lab_quality_gate_results",
            "template_lab_submit_review",
            "template_lab_rejected",
            "template_lab_template_feedback",
            "template_lab_template_scorecard",
            "template_lab_template_active",
            "template_lab_template_cooldown",
            "template_lab_template_retired",
        )
    )


def _is_derived_non_submitted_retry_policy(
    row: Mapping[str, Any],
    status: str,
    error: str,
    raw: Mapping[str, Any],
    alpha_id: str,
    simulation_url: str,
) -> bool:
    if alpha_id or simulation_url or status not in POLICY_BLOCKED_STATUSES:
        return False
    raw_text = json.dumps(raw, sort_keys=True, default=str).lower()
    source_file = _text(row.get("_source_file") or row.get("source_file")).lower()
    text = f"{status} {error} {raw_text} {source_file}"
    return any(
        marker in text
        for marker in (
            "poll_only_no_progress_url",
            "poll_only_requires_existing_progress_url",
            "template_lab_normalized_results",
            "template_lab_quality_gate_input",
            "template_lab_quality_gate_results",
        )
    )


def _row_retryable(row: Mapping[str, Any], classification: str, error_message: str, simulation_url: str) -> bool:
    explicit = row.get("retryable")
    if isinstance(explicit, bool):
        return explicit
    raw = row.get("raw_result_summary") if isinstance(row.get("raw_result_summary"), Mapping) else {}
    explicit = raw.get("retryable")
    if isinstance(explicit, bool):
        return explicit
    return _state_retryable(classification, error_message or _text(row.get("error_type")), simulation_url)


def _state_retryable(classification: str, message: str, simulation_url: str) -> bool:
    if classification == STATE_COMPLETED_MISSING_METRICS:
        return True
    if classification in {STATE_RUNTIME_TIMEOUT_WITH_PROGRESS_URL, STATE_PENDING_RUNNING_WITH_PROGRESS_URL} and simulation_url:
        return True
    if classification == STATE_FAILED_WITHOUT_PROGRESS_URL:
        return _failure_kind(message) != "invalid_expression"
    return False


def _submit_count(row: Mapping[str, Any], classification: str, simulation_url: str) -> int:
    explicit = _int_or_none(row.get("submit_count"))
    if explicit is not None:
        return explicit
    raw = row.get("raw_result_summary") if isinstance(row.get("raw_result_summary"), Mapping) else {}
    explicit = _int_or_none(raw.get("submit_count"))
    if explicit is not None:
        return explicit
    if classification in {STATE_NOT_SIMULATED, STATE_SKIPPED_MAX_BATCH, STATE_UNKNOWN} and not simulation_url:
        return 0
    return 1 if simulation_url or classification in {STATE_COMPLETED_SUCCESS, STATE_COMPLETED_QUALITY_REJECT, STATE_COMPLETED_MISSING_METRICS, STATE_FAILED_WITHOUT_PROGRESS_URL} else 0


def _poll_count(row: Mapping[str, Any]) -> int:
    explicit = _int_or_none(row.get("poll_count"))
    if explicit is not None:
        return explicit
    raw = row.get("raw_result_summary") if isinstance(row.get("raw_result_summary"), Mapping) else {}
    explicit = _int_or_none(raw.get("poll_count"))
    return explicit if explicit is not None else 0


def _duration(row: Mapping[str, Any]) -> float | None:
    for key in ("duration_seconds", "elapsed_seconds"):
        value = _float_or_none(row.get(key))
        if value is not None:
            return value
    raw = row.get("raw_result_summary") if isinstance(row.get("raw_result_summary"), Mapping) else {}
    for key in ("duration_seconds", "elapsed_seconds"):
        value = _float_or_none(raw.get(key))
        if value is not None:
            return value
    return None


def _latest_duration(records: Sequence[SimulationStateRecord]) -> float | None:
    for record in sorted(records, key=lambda item: item.last_seen_at_utc, reverse=True):
        if record.duration_seconds is not None:
            return record.duration_seconds
    return None


def _seen_at(row: Mapping[str, Any], fallback: str | None) -> str:
    for key in ("last_seen_at_utc", "first_seen_at_utc", "created_at_utc", "generated_at", "imported_at_utc", "created_at", "_loaded_at_utc"):
        value = _text(row.get(key))
        if value:
            return value
    return fallback or datetime.now(timezone.utc).isoformat()


def _split_sources(source: str) -> str:
    return _text(source)


def _first_non_empty(values: Iterable[Any]) -> str:
    for value in values:
        text = _text(value)
        if text:
            return text
    return ""


def _non_empty(values: Iterable[Any]) -> list[str]:
    return [_text(value) for value in values if _text(value)]


def _int_or_none(value: Any) -> int | None:
    try:
        if value is None or value == "":
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def _float_or_none(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _json_safe(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value
