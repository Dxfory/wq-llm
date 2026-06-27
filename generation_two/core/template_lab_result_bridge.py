"""P5B Template Lab result feedback bridge.

This sidecar imports local Template Lab simulation result JSONL, joins queue
metadata by queue_id, normalizes records for the local quality gate, and can
prepare local template feedback inputs. It does not call APIs, access
credentials, write databases, or automate Submit Alpha.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import shutil
import uuid
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    from .alpha_hashing import candidate_hash, expression_hash, family_hash, normalize_expression, settings_hash
except ImportError:  # pragma: no cover
    from alpha_hashing import candidate_hash, expression_hash, family_hash, normalize_expression, settings_hash


SCHEMA_VERSION = "2.0"
BRIDGE_EXISTING_SUCCESS_SKIPPED = "existing_success_skipped"
BRIDGE_EXISTING_SUCCESS_SKIPPED_WITH_METRICS = "existing_success_skipped_with_metrics"
BRIDGE_BLOCKED_BY_RETRY_POLICY = "blocked_by_retry_policy"
BRIDGE_SKIPPED_LIMIT = "skipped_limit"
BRIDGE_POLL_LATER_FAILED = "poll_later_failed"
BRIDGE_LIFECYCLE_ERROR = "lifecycle_error"
BRIDGE_COMPLETED_MISSING_METRICS = "completed_missing_metrics"
SKIPPED_LIMIT_STATUSES = {
    "skipped_limit",
}
SKIPPED_LIMIT_REASONS = {
    "max_submit_limit_reached",
    "max_poll_limit_reached",
    "skipped_limit",
}
NON_SUBMITTED_LIMIT_MARKERS = (
    "max_submit_limit_reached",
    "max_poll_limit_reached",
    "max_batch_size",
    "max_items",
    "not_selected_due_to_max_batch_size",
    "poll_only_requires_existing_progress_url",
)
POLL_LATER_ERROR_STATUSES = {
    "poll_later_failed",
    "poll_once_failed",
    "poll_api_error",
    "poll_later_error",
    "poll_once_api_error",
}
BRIDGE_LIFECYCLE_RETRY_STATUSES = {
    "submitted_pending_monitor",
    "still_running_with_progress_url",
    "pending_or_running_with_progress_url",
    "poll_later_pending",
    "poll_later_running",
    "poll_later_failed",
    "poll_once_failed",
    "poll_once_pending",
    "poll_once_running",
    "poll_once_incomplete",
    "poll_once_api_error",
    "poll_api_error",
    "poll_later_error",
    "interrupted_with_progress_url",
    "runtime_timeout_with_progress_url",
    "interrupted_with_progress_url",
    "interrupted_before_progress_url",
    "submit_timeout_without_progress_url",
    "submit_failed_without_progress_url",
    "api_submit_hard_timeout",
    "submit_only_checkpointed",
    "submitted_pending_poll",
    BRIDGE_POLL_LATER_FAILED,
    BRIDGE_LIFECYCLE_ERROR,
    BRIDGE_BLOCKED_BY_RETRY_POLICY,
    BRIDGE_COMPLETED_MISSING_METRICS,
}
POLICY_BLOCKED_STATUSES = {
    "failed_without_retry_permission",
    "blocked_by_retry_policy",
    "not_attempted_policy_blocked",
    "skipped_retry_failed_without_permission",
}
STATUS_RANK = {
    "simulated_success": 6,
    BRIDGE_EXISTING_SUCCESS_SKIPPED_WITH_METRICS: 5,
    BRIDGE_EXISTING_SUCCESS_SKIPPED: 5,
    "submitted_pending_monitor": 4,
    "still_running_with_progress_url": 4,
    "pending_or_running_with_progress_url": 4,
    "poll_later_pending": 4,
    "poll_later_running": 4,
    BRIDGE_POLL_LATER_FAILED: 4,
    BRIDGE_LIFECYCLE_ERROR: 4,
    BRIDGE_COMPLETED_MISSING_METRICS: 4,
    "poll_once_pending": 4,
    "poll_once_running": 4,
    "poll_once_incomplete": 4,
    "runtime_timeout_with_progress_url": 4,
    "interrupted_with_progress_url": 4,
    "submit_only_checkpointed": 4,
    "submitted_pending_poll": 4,
    BRIDGE_BLOCKED_BY_RETRY_POLICY: 4,
    "failed": 4,
    "timeout": 3,
    "interrupted_before_progress_url": 3,
    "submit_timeout_without_progress_url": 3,
    "submit_failed_without_progress_url": 3,
    "api_submit_hard_timeout": 3,
    "not_simulated": 2,
    BRIDGE_SKIPPED_LIMIT: 2,
    "unknown": 1,
}
METRIC_KEYS = ("sharpe", "fitness", "returns", "turnover", "drawdown", "margin", "long_count", "short_count")


@dataclass(frozen=True)
class TemplateLabResultBridgeRecord:
    record: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return dict(self.record)


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    if not source.exists():
        return []
    rows: list[dict[str, Any]] = []
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                value = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                value.setdefault("_source_line", line_number)
                rows.append(value)
    return rows


def load_glob(pattern: str, *, max_records: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for filename in sorted(glob.glob(pattern)):
        for row in load_jsonl(filename):
            row["_source_file"] = filename
            rows.append(row)
            if max_records is not None and len(rows) >= max_records:
                return rows
    return rows


def load_glob_with_status(pattern: str, *, max_records: int | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    filenames = sorted(glob.glob(pattern))
    rows: list[dict[str, Any]] = []
    malformed = 0
    for filename in filenames:
        before = len(rows)
        for row in load_jsonl(filename):
            row["_source_file"] = filename
            rows.append(row)
            if max_records is not None and len(rows) >= max_records:
                return rows, {
                    "results_glob": pattern,
                    "matched_files": len(filenames),
                    "row_count": len(rows),
                    "malformed_rows": malformed,
                    "truncated": True,
                }
        if len(rows) == before:
            # load_jsonl intentionally skips malformed rows; retain a conservative file-level hint.
            malformed += 0
    return rows, {
        "results_glob": pattern,
        "matched_files": len(filenames),
        "row_count": len(rows),
        "malformed_rows": malformed,
        "truncated": False,
    }


def load_template_lab_queue_index(
    queue_path: str | Path,
    chunks_glob: str | Sequence[str | Path] | None = None,
    extra_sources: Sequence[str | Path] | None = None,
) -> dict[str, dict[str, Any]]:
    rows = load_jsonl(queue_path)
    for pattern in _metadata_source_patterns(chunks_glob, extra_sources):
        rows.extend(load_glob(str(pattern)))
    index: dict[str, dict[str, Any]] = {}
    for row in rows:
        queue_id = _text(row.get("queue_id"))
        if queue_id and queue_id not in index:
            index[queue_id] = row
    return index


def enrich_result_with_queue_metadata(result: Mapping[str, Any], queue_index: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    enriched = dict(result)
    queue = queue_index.get(_text(result.get("queue_id"))) or {}
    filled: list[str] = []
    for key in (
        "candidate_id",
        "template_id",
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
        "source_template_score",
        "source_template_status",
        "source_confidence_score",
        "priority_score",
        "region",
        "universe",
        "delay",
        "neutralization",
        "decay",
        "truncation",
        "pasteurization",
        "unit_handling",
        "nan_handling",
        "language",
        "settings",
    ):
        if _empty(enriched.get(key)) and key in queue:
            enriched[key] = queue.get(key)
            filled.append(key)
    if _empty(enriched.get("expression")) and queue.get("expression"):
        enriched["expression"] = queue.get("expression")
        filled.append("expression")
    enriched["queue_metadata_found"] = bool(queue)
    enriched["bridge_enriched_fields"] = filled
    enriched["queue_record"] = dict(queue) if queue else None
    return enriched


def classify_template_lab_result(row: Mapping[str, Any]) -> str:
    status = _text(row.get("simulation_status")).lower()
    error = _text(row.get("error_message")).lower()
    alpha_id = _text(row.get("alpha_id"))
    simulation_url = _text(row.get("simulation_url"))
    if status in {"existing_success_skipped_with_metrics", "skipped_existing_success_with_metrics"}:
        return BRIDGE_EXISTING_SUCCESS_SKIPPED_WITH_METRICS
    if status == "skipped_existing_success" or error == "existing_completed_success_with_alpha_id":
        if _has_required_metrics(row):
            return BRIDGE_EXISTING_SUCCESS_SKIPPED_WITH_METRICS
        return BRIDGE_EXISTING_SUCCESS_SKIPPED
    if status in POLICY_BLOCKED_STATUSES or error in POLICY_BLOCKED_STATUSES:
        return BRIDGE_BLOCKED_BY_RETRY_POLICY
    if status in SKIPPED_LIMIT_STATUSES or error in SKIPPED_LIMIT_REASONS:
        return BRIDGE_SKIPPED_LIMIT
    if status in {"poll_only_no_progress_url", "not_selected_due_to_max_batch_size"}:
        return BRIDGE_SKIPPED_LIMIT
    if not alpha_id and not simulation_url and any(marker in f"{status} {error}" for marker in NON_SUBMITTED_LIMIT_MARKERS):
        return BRIDGE_SKIPPED_LIMIT
    if status in POLL_LATER_ERROR_STATUSES or error in POLL_LATER_ERROR_STATUSES:
        return BRIDGE_POLL_LATER_FAILED
    if status in BRIDGE_LIFECYCLE_RETRY_STATUSES:
        return status
    if alpha_id and status in {"simulation_completed_missing_metrics", BRIDGE_COMPLETED_MISSING_METRICS}:
        return BRIDGE_COMPLETED_MISSING_METRICS
    if alpha_id and (status in {"simulation_succeeded", "success", "completed", "complete"} or "succeeded" in status):
        return "simulated_success" if _has_required_metrics(row) else BRIDGE_COMPLETED_MISSING_METRICS
    if status in {"skipped_max_batch_size", "skipped_after_stop"} or "not_selected_due_to_max_batch_size" in error or "stopped_on_error_count" in error:
        return "not_simulated"
    if "timeout" in status or "timeout" in error or "simulation_stale_timeout" in error:
        return "timeout"
    if "failed" in status or error:
        return "failed"
    return "unknown"


def normalize_template_lab_result(
    row: Mapping[str, Any],
    *,
    source_file: str | None = None,
    source_line: int | None = None,
    existing_success_index: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    bridge_status = classify_template_lab_result(row)
    existing_success = _lookup_existing_success(row, existing_success_index or {}) if _is_existing_success_skip_status(bridge_status) else {}
    settings = _settings(row)
    expression = _text(row.get("expression"))
    normalized_expression = normalize_expression(expression)
    expr_hash = expression_hash(normalized_expression)
    set_hash = settings_hash(settings)
    cand_hash = candidate_hash(expr_hash, set_hash)
    fam_hash = family_hash(expression, settings, field_family=_text(row.get("field_family")) or None)
    alpha_id = _text(row.get("alpha_id"))
    result_hash = _result_hash(row, cand_hash)
    normalized_status = _quality_status(bridge_status, row)
    imported_at = _utc_now()
    metric_source = row if bridge_status != "not_simulated" else {}
    metric_preserved = False
    if _is_existing_success_skip_status(bridge_status) and existing_success:
        metric_source = _merge_existing_success_metrics(row, existing_success)
        metric_preserved = any(_number(row.get(key)) is None and _number(metric_source.get(key)) is not None for key in METRIC_KEYS)
    if bridge_status == BRIDGE_EXISTING_SUCCESS_SKIPPED and _has_required_metrics(metric_source):
        bridge_status = BRIDGE_EXISTING_SUCCESS_SKIPPED_WITH_METRICS
    if _is_existing_success_skip_status(bridge_status):
        existing_success_alpha_id = _text(row.get("existing_success_alpha_id") or row.get("alpha_id") or existing_success.get("alpha_id"))
        existing_success_source_file = _existing_success_source_file(row, existing_success)
        existing_success_source_status = _text(
            row.get("existing_success_source_status")
            or existing_success.get("simulation_status")
            or existing_success.get("latest_status")
            or existing_success.get("status")
        )
    else:
        existing_success_alpha_id = ""
        existing_success_source_file = ""
        existing_success_source_status = ""
    record = {
        "schema_version": SCHEMA_VERSION,
        "import_id": "tlab_import_" + result_hash[:16],
        "result_id": "tlab_res_" + result_hash[:16],
        "source_file": source_file or row.get("_source_file"),
        "source_line": source_line or row.get("_source_line"),
        "queue_id": _text(row.get("queue_id")) or None,
        "candidate_id": _text(row.get("candidate_id")) or None,
        "template_id": _text(row.get("template_id")) or None,
        "template_signature": _text(row.get("template_signature")) or None,
        "expression": expression,
        "normalized_expression": normalized_expression,
        "expression_hash": expr_hash,
        "settings_hash": set_hash,
        "candidate_hash": cand_hash,
        "family_hash": fam_hash,
        "economic_theme": _text(row.get("economic_theme")) or None,
        "economic_rationale": _text(row.get("economic_rationale")) or None,
        "generation_mode": _text(row.get("generation_mode")) or None,
        "field_family": _text(row.get("field_family")) or None,
        "operator_family": row.get("operator_family") if isinstance(row.get("operator_family"), list) else [],
        "balanced_rank": _number(row.get("balanced_rank")),
        "balanced_priority_score": _number(row.get("balanced_priority_score")),
        "control_group_tag": _text(row.get("control_group_tag")) or None,
        "preflight_status": _text(row.get("preflight_status")) or None,
        "region": settings["region"],
        "universe": settings["universe"],
        "delay": settings["delay"],
        "neutralization": settings["neutralization"],
        "decay": settings["decay"],
        "truncation": settings["truncation"],
        "pasteurization": settings["pasteurization"],
        "unit_handling": settings["unitHandling"],
        "nan_handling": settings["nanHandling"],
        "language": settings["language"],
        "simulation_status": _text(row.get("simulation_status")) or None,
        "bridge_status": bridge_status,
        "normalized_status": normalized_status,
        "alpha_id": alpha_id or None,
        "sharpe": _number(metric_source.get("sharpe")),
        "fitness": _number(metric_source.get("fitness")),
        "returns": _number(metric_source.get("returns")),
        "turnover": _number(metric_source.get("turnover")),
        "drawdown": _number(metric_source.get("drawdown")),
        "margin": _number(metric_source.get("margin")),
        "long_count": _number(metric_source.get("long_count")),
        "short_count": _number(metric_source.get("short_count")),
        "checks": row.get("checks") if isinstance(row.get("checks"), dict) else {"pass": [], "fail": [], "warning": [], "pending": [], "error": [], "raw": []},
        "warnings": row.get("warnings") if isinstance(row.get("warnings"), list) else [],
        "raw_result_summary": row.get("raw_result_summary") if isinstance(row.get("raw_result_summary"), dict) else {},
        "simulation_url": _text(row.get("simulation_url")) or None,
        "error_message": _text(row.get("error_message")) or None,
        "error_type": _error_type(bridge_status, row),
        "existing_success_alpha_id": existing_success_alpha_id or None,
        "existing_success_source_file": existing_success_source_file or None,
        "existing_success_source_status": existing_success_source_status or None,
        "already_counted": _is_existing_success_skip_status(bridge_status),
        "metric_preserved_from_existing_success": metric_preserved,
        "source_template_score": _number(row.get("source_template_score")),
        "source_template_status": _text(row.get("source_template_status")) or None,
        "source_confidence_score": _number(row.get("source_confidence_score")),
        "priority_score": _number(row.get("priority_score")),
        "imported_at_utc": imported_at,
        "imported_at": imported_at,
        "created_at": imported_at,
        "is_dry_run": bridge_status == "not_simulated" and _text(row.get("simulation_status")) == "dry_run_planned",
        "dedup_key": alpha_id or _dedup_key(row, cand_hash),
        "dedup_method": "alpha_id" if alpha_id else "queue_expression_settings",
        "result_hash": result_hash,
        "is_punishable_template_failure": False,
        "queue_metadata_found": bool(row.get("queue_metadata_found")),
        "bridge_enriched_fields": list(row.get("bridge_enriched_fields") or []),
        "raw_payload": dict(row),
    }
    record["instrumentType"] = settings["instrumentType"]
    return record


def build_template_lab_feedback_bridge(
    *,
    results: Sequence[Mapping[str, Any]],
    queue_index: Mapping[str, Mapping[str, Any]],
    historical_results: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    enriched = [enrich_result_with_queue_metadata(row, queue_index) for row in results]
    historical_enriched = [enrich_result_with_queue_metadata(row, queue_index) for row in historical_results or []]
    existing_success_index = build_existing_success_index([*enriched, *historical_enriched])
    normalized = [
        normalize_template_lab_result(
            row,
            source_file=row.get("_source_file"),
            source_line=row.get("_source_line"),
            existing_success_index=existing_success_index,
        )
        for row in enriched
    ]
    deduped = deduplicate_bridge_records(normalized)
    quality_gate_input = [row for row in deduped if not _is_existing_success_skip_status(_text(row.get("bridge_status")))]
    summary = summarize_bridge(results, deduped, queue_index)
    return {"normalized": deduped, "quality_gate_input": quality_gate_input, "summary": summary}


def build_existing_success_index(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Index local completed successes for skipped-existing-success metric recovery."""

    index: dict[str, dict[str, Any]] = {}
    candidates: list[Mapping[str, Any]] = list(rows)
    candidates.extend(_load_referenced_existing_success_rows(rows))
    for row in candidates:
        if not _is_existing_success_metric_source(row):
            continue
        stored = dict(row)
        for key in _existing_success_lookup_keys(row):
            current = index.get(key)
            if current is None or _existing_success_evidence_score(stored) > _existing_success_evidence_score(current):
                index[key] = stored
    return index


def deduplicate_bridge_records(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    buckets: dict[str, dict[str, Any]] = {}
    for record in records:
        key = _text(record.get("alpha_id")) or _text(record.get("dedup_key")) or _text(record.get("result_hash"))
        current = buckets.get(key)
        if current is None or _record_score(record) > _record_score(current):
            buckets[key] = dict(record)
    return list(buckets.values())


def summarize_bridge(
    raw_results: Sequence[Mapping[str, Any]],
    normalized: Sequence[Mapping[str, Any]],
    queue_index: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    enriched_candidate = sum(1 for row in normalized if "candidate_id" in (row.get("bridge_enriched_fields") or []))
    enriched_template = sum(1 for row in normalized if "template_id" in (row.get("bridge_enriched_fields") or []))
    rows_with_candidate = sum(1 for row in normalized if row.get("candidate_id"))
    rows_with_template = sum(1 for row in normalized if row.get("template_id"))
    missing_template = sum(1 for row in normalized if not row.get("template_id"))
    missing_metric_rows = [
        row
        for row in normalized
        if row.get("alpha_id") and not _has_required_metrics(row) and not bool(row.get("metric_preserved_from_existing_success"))
    ]
    existing_success_skipped_count = sum(1 for row in normalized if row.get("bridge_status") == BRIDGE_EXISTING_SUCCESS_SKIPPED)
    existing_success_skipped_with_metrics_count = sum(
        1 for row in normalized if row.get("bridge_status") == BRIDGE_EXISTING_SUCCESS_SKIPPED_WITH_METRICS
    )
    return {
        "result_rows_read": len(raw_results),
        "queue_metadata_rows_loaded": len(queue_index),
        "rows_with_candidate_id": rows_with_candidate,
        "rows_with_template_id": rows_with_template,
        "rows_newly_enriched_candidate_id": enriched_candidate,
        "rows_newly_enriched_template_id": enriched_template,
        "rows_enriched_with_candidate_id": enriched_candidate,
        "rows_enriched_with_template_id": enriched_template,
        "rows_still_missing_template_id": missing_template,
        "bridge_status_distribution": dict(sorted(Counter(row.get("bridge_status") for row in normalized).items())),
        "not_simulated_count": sum(1 for row in normalized if row.get("bridge_status") == "not_simulated"),
        "skipped_limit_count": sum(1 for row in normalized if row.get("bridge_status") == BRIDGE_SKIPPED_LIMIT),
        "lifecycle_error_count": sum(1 for row in normalized if row.get("bridge_status") in {BRIDGE_POLL_LATER_FAILED, BRIDGE_LIFECYCLE_ERROR}),
        "simulated_success_count": sum(1 for row in normalized if row.get("bridge_status") == "simulated_success"),
        "simulated_success_with_metrics": sum(1 for row in normalized if row.get("bridge_status") == "simulated_success" and _has_required_metrics(row)),
        "completed_missing_metrics": sum(1 for row in normalized if row.get("bridge_status") == BRIDGE_COMPLETED_MISSING_METRICS),
        "rows_with_alpha_id_but_missing_metrics": len(missing_metric_rows),
        "completed_success_count": sum(1 for row in normalized if row.get("bridge_status") == "simulated_success"),
        "existing_success_skipped_count": existing_success_skipped_count,
        "existing_success_skipped_with_metrics_count": existing_success_skipped_with_metrics_count,
        "existing_success_skipped_missing_metrics_count": existing_success_skipped_count,
        "metric_preserved_from_existing_success_count": sum(1 for row in normalized if row.get("metric_preserved_from_existing_success")),
        "quality_gate_excluded_existing_success_count": existing_success_skipped_count + existing_success_skipped_with_metrics_count,
        "quality_gate_excluded_skipped_limit_count": sum(1 for row in normalized if row.get("bridge_status") == BRIDGE_SKIPPED_LIMIT),
        "failed_count": sum(1 for row in normalized if row.get("bridge_status") == "failed"),
        "timeout_count": sum(1 for row in normalized if row.get("bridge_status") == "timeout"),
        "unknown_count": sum(1 for row in normalized if row.get("bridge_status") == "unknown"),
        "top_templates_by_simulated_records": dict(Counter(row.get("template_id") for row in normalized if row.get("bridge_status") == "simulated_success").most_common(10)),
        "top_templates_missing_metadata": dict(Counter(row.get("queue_id") for row in normalized if not row.get("template_id")).most_common(10)),
    }


def write_bridge_outputs(
    *,
    normalized: Sequence[Mapping[str, Any]],
    quality_gate_input: Sequence[Mapping[str, Any]],
    summary_text: str,
    out_normalized: str | Path,
    out_quality_input: str | Path,
    summary_out: str | Path,
    out_timeout: str | Path | None = None,
    dry_run: bool = False,
) -> None:
    if dry_run:
        return
    _write_jsonl_atomic(Path(out_normalized), normalized)
    _write_jsonl_atomic(Path(out_quality_input), quality_gate_input)
    if out_timeout is not None:
        timeout_rows = [row for row in normalized if row.get("bridge_status") == "timeout"]
        _write_jsonl_atomic(Path(out_timeout), timeout_rows)
    _write_text_atomic(Path(summary_out), summary_text)


def render_bridge_summary(
    *,
    summary: Mapping[str, Any],
    normalized: Sequence[Mapping[str, Any]],
    out_normalized: str | Path,
    out_quality_input: str | Path,
    summary_out: str | Path,
    quality_gate_status: str = "not_run",
    template_feedback_status: str = "not_run",
    dry_run: bool = False,
) -> str:
    status_distribution = summary.get("bridge_status_distribution") if isinstance(summary.get("bridge_status_distribution"), Mapping) else {}
    top_simulated = summary.get("top_templates_by_simulated_records") if isinstance(summary.get("top_templates_by_simulated_records"), Mapping) else {}
    missing = summary.get("top_templates_missing_metadata") if isinstance(summary.get("top_templates_missing_metadata"), Mapping) else {}
    lines = [
        "# Template Lab Result Bridge Summary",
        "",
        "No WorldQuant API call was made. Submit Alpha remains manual.",
        "",
        "## Counts",
        "",
        f"- result rows read: {summary.get('result_rows_read', 0)}",
        f"- queue metadata rows loaded: {summary.get('queue_metadata_rows_loaded', 0)}",
        f"- rows with candidate_id: {summary.get('rows_with_candidate_id', 0)}",
        f"- rows with template_id: {summary.get('rows_with_template_id', 0)}",
        f"- rows newly enriched with candidate_id: {summary.get('rows_newly_enriched_candidate_id', summary.get('rows_enriched_with_candidate_id', 0))}",
        f"- rows newly enriched with template_id: {summary.get('rows_newly_enriched_template_id', summary.get('rows_enriched_with_template_id', 0))}",
        f"- rows still missing template_id: {summary.get('rows_still_missing_template_id', 0)}",
        f"- not_simulated count: {summary.get('not_simulated_count', 0)}",
        f"- skipped_limit count: {summary.get('skipped_limit_count', 0)}",
        f"- lifecycle error count: {summary.get('lifecycle_error_count', 0)}",
        f"- simulated_success count: {summary.get('simulated_success_count', 0)}",
        f"- simulated_success with metrics: {summary.get('simulated_success_with_metrics', 0)}",
        f"- completed_missing_metrics count: {summary.get('completed_missing_metrics', 0)}",
        f"- rows with alpha_id but missing metrics: {summary.get('rows_with_alpha_id_but_missing_metrics', 0)}",
        f"- completed_success count: {summary.get('completed_success_count', 0)}",
        f"- existing_success_skipped count: {summary.get('existing_success_skipped_count', 0)}",
        f"- existing_success_skipped_with_metrics count: {summary.get('existing_success_skipped_with_metrics_count', 0)}",
        f"- existing_success_skipped_missing_metrics count: {summary.get('existing_success_skipped_missing_metrics_count', 0)}",
        f"- metric_preserved_from_existing_success count: {summary.get('metric_preserved_from_existing_success_count', 0)}",
        f"- quality gate excluded existing success count: {summary.get('quality_gate_excluded_existing_success_count', 0)}",
        f"- quality gate excluded skipped limit count: {summary.get('quality_gate_excluded_skipped_limit_count', 0)}",
        f"- failed count: {summary.get('failed_count', 0)}",
        f"- timeout count: {summary.get('timeout_count', 0)}",
        f"- unknown count: {summary.get('unknown_count', 0)}",
        f"- dry_run: {dry_run}",
        "",
        "## Bridge Status Distribution",
        "",
    ]
    _append_counter(lines, status_distribution)
    lines.extend(["", "## Top Templates By Simulated Records", ""])
    _append_counter(lines, top_simulated)
    lines.extend(["", "## Top Queue IDs Missing Template Metadata", ""])
    _append_counter(lines, missing)
    lines.extend(["", "## Sample Normalized Rows", ""])
    for row in normalized[:10]:
        lines.append(
            f"- queue_id={row.get('queue_id')} template_id={row.get('template_id')} "
            f"bridge_status={row.get('bridge_status')} alpha_id={row.get('alpha_id')} "
            f"sharpe={row.get('sharpe')} fitness={row.get('fitness')}"
        )
    if not normalized:
        lines.append("- None")
    lines.extend(
        [
            "",
            "## Local Follow-On Status",
            "",
            f"- quality gate run status: {quality_gate_status}",
            f"- template feedback run status: {template_feedback_status}",
            "",
            "## Output Paths",
            "",
            f"- normalized results: {Path(out_normalized).as_posix()}",
            f"- quality gate input: {Path(out_quality_input).as_posix()}",
            f"- summary report: {Path(summary_out).as_posix()}",
            "",
            "## Recommended Next Commands",
            "",
            "Build bridge outputs only:",
            "",
            "```bash",
            "python generation_two/tools/build_template_lab_result_bridge.py --verbose",
            "```",
            "",
            "Build bridge outputs and run local quality gate plus template feedback:",
            "",
            "```bash",
            "python generation_two/tools/build_template_lab_result_bridge.py --run-quality-gate --run-template-feedback --verbose",
            "```",
        ]
    )
    return "\n".join(lines) + "\n"


def _quality_status(bridge_status: str, row: Mapping[str, Any]) -> str:
    if bridge_status == "simulated_success":
        return "success"
    if _is_existing_success_skip_status(bridge_status):
        return BRIDGE_EXISTING_SUCCESS_SKIPPED
    if bridge_status == BRIDGE_BLOCKED_BY_RETRY_POLICY:
        return BRIDGE_BLOCKED_BY_RETRY_POLICY
    if bridge_status == BRIDGE_SKIPPED_LIMIT:
        return "skipped_limit"
    if bridge_status == BRIDGE_COMPLETED_MISSING_METRICS:
        return BRIDGE_COMPLETED_MISSING_METRICS
    if bridge_status in BRIDGE_LIFECYCLE_RETRY_STATUSES:
        return _lifecycle_quality_status(bridge_status, row)
    if bridge_status == "not_simulated":
        return "unknown"
    if bridge_status == "timeout":
        return "timeout"
    if bridge_status == "failed":
        error = _text(row.get("error_message")).lower()
        if "fastexpr" in error:
            return "fastexpr_error"
        if "syntax" in error or "parse" in error:
            return "syntax_error"
        return "platform_error"
    return "unknown"


def _error_type(bridge_status: str, row: Mapping[str, Any]) -> str | None:
    if _is_existing_success_skip_status(bridge_status):
        return bridge_status
    if bridge_status == BRIDGE_BLOCKED_BY_RETRY_POLICY:
        return _text(row.get("error_type")) or _text(row.get("error_message")) or BRIDGE_BLOCKED_BY_RETRY_POLICY
    if bridge_status == BRIDGE_SKIPPED_LIMIT:
        return _skipped_limit_reason(row)
    if bridge_status == BRIDGE_COMPLETED_MISSING_METRICS:
        return _text(row.get("error_type")) or _text(row.get("error_message")) or "alpha_details_missing"
    if bridge_status in BRIDGE_LIFECYCLE_RETRY_STATUSES:
        return _lifecycle_error_type(bridge_status, row)
    if bridge_status == "not_simulated":
        return "not_simulated"
    if bridge_status == "timeout":
        return "timeout"
    if bridge_status == "failed":
        return _text(row.get("error_message")) or "failed"
    return None


def _lifecycle_quality_status(bridge_status: str, row: Mapping[str, Any]) -> str:
    error_type = _text(row.get("error_type"))
    error_message = _text(row.get("error_message"))
    if bridge_status in {BRIDGE_POLL_LATER_FAILED, BRIDGE_LIFECYCLE_ERROR} or error_type in POLL_LATER_ERROR_STATUSES or error_message in POLL_LATER_ERROR_STATUSES:
        return BRIDGE_POLL_LATER_FAILED
    if error_type in {
        "user_interrupt_after_submit",
        "user_interrupt_before_submit_confirmed",
        "api_submit_timeout",
        "api_submit_hard_timeout",
        "api_submit_error",
    }:
        return error_type
    return bridge_status


def _lifecycle_error_type(bridge_status: str, row: Mapping[str, Any]) -> str:
    error_type = _text(row.get("error_type"))
    error_message = _text(row.get("error_message"))
    if bridge_status in {BRIDGE_POLL_LATER_FAILED, BRIDGE_LIFECYCLE_ERROR} or error_type in POLL_LATER_ERROR_STATUSES or error_message in POLL_LATER_ERROR_STATUSES:
        return error_message if error_message in POLL_LATER_ERROR_STATUSES else BRIDGE_POLL_LATER_FAILED
    if error_type:
        return error_type
    if bridge_status == "interrupted_with_progress_url":
        return "user_interrupt_after_submit"
    if bridge_status == "runtime_timeout_with_progress_url":
        return "runtime_timeout_with_progress_url"
    if bridge_status == "interrupted_before_progress_url":
        return "user_interrupt_before_submit_confirmed"
    if bridge_status == "submit_timeout_without_progress_url":
        if _text(row.get("error_type")) == "api_submit_hard_timeout":
            return "api_submit_hard_timeout"
        return "api_submit_timeout"
    if bridge_status == "api_submit_hard_timeout":
        return "api_submit_hard_timeout"
    if bridge_status == "submit_failed_without_progress_url":
        return "submit_failed_without_progress_url"
    return bridge_status


def _settings(row: Mapping[str, Any]) -> dict[str, Any]:
    settings = row.get("settings") if isinstance(row.get("settings"), Mapping) else {}
    return {
        "region": _text(row.get("region") or settings.get("region")) or "USA",
        "universe": _text(row.get("universe") or settings.get("universe")) or "TOP3000",
        "delay": _int(row.get("delay") if row.get("delay") not in (None, "") else settings.get("delay", 1), 1),
        "neutralization": _text(row.get("neutralization") or settings.get("neutralization")) or "SECTOR",
        "decay": _int(row.get("decay") if row.get("decay") not in (None, "") else settings.get("decay", 0), 0),
        "truncation": _float(row.get("truncation") if row.get("truncation") not in (None, "") else settings.get("truncation", 0.08), 0.08),
        "pasteurization": _text(row.get("pasteurization") or settings.get("pasteurization")) or "ON",
        "unitHandling": _text(row.get("unit_handling") or settings.get("unit_handling") or row.get("unitHandling")) or "VERIFY",
        "nanHandling": _text(row.get("nan_handling") or settings.get("nan_handling") or row.get("nanHandling")) or "OFF",
        "language": _text(row.get("language") or settings.get("language")) or "FASTEXPR",
        "instrumentType": _text(row.get("instrumentType") or row.get("instrument_type") or settings.get("instrumentType") or settings.get("instrument_type")) or "EQUITY",
    }


def _skipped_limit_reason(row: Mapping[str, Any]) -> str:
    text = f"{_text(row.get('simulation_status')).lower()} {_text(row.get('error_message')).lower()}"
    for marker in ("max_submit_limit_reached", "max_poll_limit_reached", "not_selected_due_to_max_batch_size", "max_batch_size"):
        if marker in text:
            return marker
    if "poll_only_requires_existing_progress_url" in text or "poll_only_no_progress_url" in text:
        return "not_submitted_due_to_limit"
    return "skipped_limit"


def _metadata_source_patterns(
    chunks_glob: str | Sequence[str | Path] | None,
    extra_sources: Sequence[str | Path] | None,
) -> list[str | Path]:
    patterns: list[str | Path] = []
    if chunks_glob:
        if isinstance(chunks_glob, (str, Path)):
            patterns.append(chunks_glob)
        else:
            patterns.extend(chunks_glob)
    patterns.extend(extra_sources or [])
    patterns.extend(
        [
            Path("generation_two/memory/template_lab_balanced_queue.jsonl"),
            Path("generation_two/memory/template_lab_balanced_chunks/*.jsonl"),
            Path("generation_two/memory/template_lab_simulation_queue.jsonl"),
            Path("generation_two/memory/template_lab_smoke_chunks/*.jsonl"),
        ]
    )
    seen: set[str] = set()
    unique: list[str | Path] = []
    for pattern in patterns:
        key = str(pattern)
        if key not in seen:
            seen.add(key)
            unique.append(pattern)
    return unique


def _dedup_key(row: Mapping[str, Any], cand_hash: str) -> str:
    return "|".join([_text(row.get("queue_id")), cand_hash])


def _result_hash(row: Mapping[str, Any], cand_hash: str) -> str:
    payload = "|".join([_text(row.get("queue_id")), _text(row.get("alpha_id")), cand_hash, _text(row.get("simulation_url")), _text(row.get("simulation_status"))])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _record_score(record: Mapping[str, Any]) -> tuple[int, int, int, int]:
    status_score = STATUS_RANK.get(_text(record.get("bridge_status")), 0)
    raw_metric_success_bonus = 1 if _text(record.get("bridge_status")) == "simulated_success" and _has_required_metrics(record) else 0
    required_metric_count = sum(1 for key in ("sharpe", "fitness", "returns", "turnover", "drawdown") if _number(record.get(key)) is not None)
    info = 0
    for key in ("sharpe", "fitness", "turnover", "simulation_url", "template_id", "candidate_id"):
        if record.get(key) not in (None, ""):
            info += 1
    return status_score, raw_metric_success_bonus, required_metric_count, info


def _has_required_metrics(row: Mapping[str, Any]) -> bool:
    return all(_number(row.get(key)) is not None for key in ("sharpe", "fitness", "returns", "turnover", "drawdown"))


def _lookup_existing_success(row: Mapping[str, Any], index: Mapping[str, Mapping[str, Any]]) -> Mapping[str, Any]:
    for key in _existing_success_lookup_keys(row, include_expression=False):
        value = index.get(key)
        if value is not None:
            return value
    return {}


def _existing_success_lookup_keys(row: Mapping[str, Any], *, include_expression: bool = True) -> list[str]:
    keys: list[str] = []
    alpha_id = _text(row.get("alpha_id") or row.get("existing_success_alpha_id") or row.get("regular_alpha_id"))
    if alpha_id:
        keys.append(f"alpha_id:{alpha_id}")
    queue_id = _text(row.get("queue_id"))
    if queue_id:
        keys.append(f"queue_id:{queue_id}")
    candidate_id = _text(row.get("candidate_id"))
    if candidate_id:
        keys.append(f"candidate_id:{candidate_id}")
    expression = _text(row.get("expression") or row.get("proposed_variant_expression"))
    if include_expression and expression:
        keys.append(f"expr_settings:{expression_hash(normalize_expression(expression))}|{settings_hash(_settings(row))}")
    return keys


def _merge_existing_success_metrics(row: Mapping[str, Any], existing_success: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(row)
    for key in METRIC_KEYS:
        if _number(merged.get(key)) is None and existing_success.get(key) not in (None, ""):
            merged[key] = existing_success.get(key)
    if not isinstance(merged.get("checks"), dict) and isinstance(existing_success.get("checks"), dict):
        merged["checks"] = existing_success.get("checks")
    if not _text(merged.get("simulation_url")) and _text(existing_success.get("simulation_url")):
        merged["simulation_url"] = existing_success.get("simulation_url")
    return merged


def _existing_success_source_file(row: Mapping[str, Any], existing_success: Mapping[str, Any]) -> str:
    raw = row.get("raw_result_summary") if isinstance(row.get("raw_result_summary"), Mapping) else {}
    return _text(row.get("existing_success_source_file") or raw.get("source_file") or existing_success.get("_source_file") or existing_success.get("source_file"))


def _load_referenced_existing_success_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    loaded: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        if not _is_existing_success_skip_status(classify_template_lab_result(row)):
            continue
        raw = row.get("raw_result_summary") if isinstance(row.get("raw_result_summary"), Mapping) else {}
        for source in _split_sources(_text(row.get("existing_success_source_file") or raw.get("source_file"))):
            load_source = _resolve_source_path(source)
            if load_source in seen:
                continue
            seen.add(load_source)
            loaded.extend(load_jsonl(load_source))
    return loaded


def _split_sources(value: str) -> list[str]:
    if not value:
        return []
    return [part.strip() for part in value.split(";") if part.strip()]


def _resolve_source_path(value: str) -> str:
    if not value:
        return value
    if Path(value).exists():
        return value
    normalized = value.replace("\\", "/")
    if normalized != value and Path(normalized).exists():
        return normalized
    return value


def _metric_info_score(row: Mapping[str, Any]) -> int:
    return sum(1 for key in METRIC_KEYS if _number(row.get(key)) is not None)


def _existing_success_evidence_score(row: Mapping[str, Any]) -> tuple[int, int, int]:
    status = classify_template_lab_result(row)
    raw_success_score = 1 if status == "simulated_success" else 0
    return (raw_success_score, int(_has_required_metrics(row)), _metric_info_score(row))


def _is_existing_success_metric_source(row: Mapping[str, Any]) -> bool:
    if not _has_required_metrics(row):
        return False
    status = classify_template_lab_result(row)
    return status in {"simulated_success", BRIDGE_EXISTING_SUCCESS_SKIPPED_WITH_METRICS}


def _is_existing_success_skip_status(status: str) -> bool:
    return status in {BRIDGE_EXISTING_SUCCESS_SKIPPED, BRIDGE_EXISTING_SUCCESS_SKIPPED_WITH_METRICS}


def _empty(value: Any) -> bool:
    return value in (None, "", [], {})


def _number(value: Any) -> float | None:
    if value in (None, "") or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value).strip())
    except ValueError:
        return None


def _int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _text(value: Any) -> str:
    if value is None or isinstance(value, bool):
        return ""
    return str(value).strip()


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _write_jsonl_atomic(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _temp_path(path)
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False))
            handle.write("\n")
    _backup_existing(path)
    os.replace(tmp, path)


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _temp_path(path)
    try:
        tmp.write_text(text, encoding="utf-8")
        _backup_existing(path)
        os.replace(tmp, path)
    except PermissionError:
        if tmp.exists():
            tmp.unlink()
        _backup_existing(path)
        path.write_text(text, encoding="utf-8")


def _backup_existing(path: Path) -> None:
    if path.exists():
        backup = path.with_name(f"{path.name}.{_backup_tag()}.bak")
        shutil.copy2(path, backup)


def _temp_path(path: Path) -> Path:
    return path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")


def _backup_tag() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")


def _append_counter(lines: list[str], values: Mapping[Any, Any]) -> None:
    if not values:
        lines.append("- None")
        return
    for key, value in values.items():
        lines.append(f"- {key}: {value}")
