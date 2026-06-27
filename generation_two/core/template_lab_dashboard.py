"""Read-only Template Lab mining dashboard aggregator.

P7 is a sidecar reporting layer. It reads local Template Lab sidecar artifacts,
deduplicates them into a best-known global view, and writes dashboard outputs.
It does not import API clients, submit simulations, poll simulations, write
databases, or automate Submit Alpha.
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from typing import Any, Iterable, Mapping, Sequence


DEFAULT_RESULTS_DIR = Path("generation_two/memory/template_lab_simulation_results")
DEFAULT_REPORTS_DIR = Path("generation_two/reports")
DEFAULT_CHUNKS_DIR = Path("generation_two/memory/template_lab_balanced_chunks")
DEFAULT_BALANCED_QUEUE = Path("generation_two/memory/template_lab_balanced_queue.jsonl")
DEFAULT_AUTO_LOOP_STATE = Path("generation_two/memory/template_lab_auto_loop_state.json")
DEFAULT_AUTO_LOOP_SUMMARY = Path("generation_two/reports/template_lab_auto_loop_summary.md")

DEFAULT_OUT_MD = Path("generation_two/reports/template_lab_mining_dashboard.md")
DEFAULT_OUT_JSON = Path("generation_two/memory/template_lab_mining_dashboard.json")
DEFAULT_OUT_GLOBAL_CSV = Path("generation_two/memory/template_lab_global_results.csv")
DEFAULT_OUT_TEMPLATE_CSV = Path("generation_two/memory/template_lab_template_leaderboard.csv")
DEFAULT_OUT_FIELD_CSV = Path("generation_two/memory/template_lab_field_leaderboard.csv")
DEFAULT_OUT_TRANSFORM_CSV = Path("generation_two/memory/template_lab_transform_leaderboard.csv")
DEFAULT_TRUSTED_RESULT_INDEX = Path("generation_two/memory/template_lab_trusted_result_index.json")
DEFAULT_COLLISION_QUARANTINE = Path("generation_two/memory/template_lab_collision_quarantine.json")

REQUIRED_METRICS = ("sharpe", "fitness", "returns", "turnover", "drawdown")
OPTIONAL_METRICS = ("margin", "long_count", "short_count")
GLOBAL_COLUMNS = (
    "queue_id",
    "chunk_id",
    "candidate_id",
    "template_id",
    "alpha_id",
    "expression",
    "bridge_status",
    "quality_decision",
    "quality_reason",
    "sharpe",
    "fitness",
    "returns",
    "turnover",
    "drawdown",
    "margin",
    "long_count",
    "short_count",
    "simulation_status",
    "source_file",
    "provenance_status",
    "trusted_for_dashboard",
    "trusted_for_duplicate_exclusion",
)
TEMPLATE_COLUMNS = (
    "template_id",
    "total_candidates_observed",
    "simulated_success_count",
    "quality_reject_count",
    "submit_review_count",
    "lifecycle_neutral_count",
    "mean_sharpe",
    "median_sharpe",
    "max_sharpe",
    "mean_fitness",
    "median_fitness",
    "max_fitness",
    "positive_sharpe_rate",
    "positive_fitness_rate",
    "low_sharpe_rate",
    "pending_count",
    "evidence_count",
    "confidence_score",
    "recommendation",
)
LEADERBOARD_COLUMNS = (
    "kind",
    "name",
    "samples",
    "mean_sharpe",
    "max_sharpe",
    "mean_fitness",
    "max_fitness",
    "quality_reject_count",
    "submit_review_count",
    "best_queue_id",
    "best_expression",
    "recommendation",
)

DERIVED_RESULT_FILE_MARKERS = (
    "quality_gate_input",
    "quality_gate_results",
    "quality_rejected_memory",
    "submit_review_pool",
    "template_feedback_results",
    "template_scorecard",
    "template_active",
    "template_cooldown",
    "template_retired",
    "timeout_memory",
)
QUALITY_FILE_MARKERS = (
    "quality_gate_results",
    "quality_rejected_memory",
    "submit_review_pool",
)
SUCCESS_STATUSES = {
    "simulation_succeeded",
    "simulated_success",
}
EXISTING_SUCCESS_STATUSES = {
    "existing_success_skipped",
    "existing_success_skipped_with_metrics",
    "skipped_existing_success",
    "skipped_existing_success_with_metrics",
}
PENDING_STATUSES = {
    "submitted_pending_monitor",
    "submitted_pending_poll",
    "still_running_with_progress_url",
    "pending_or_running_with_progress_url",
    "poll_later_pending",
    "poll_later_running",
    "poll_once_pending",
    "poll_once_running",
    "poll_once_incomplete",
}
LIFECYCLE_STATUSES = {
    "poll_later_failed",
    "poll_once_failed",
    "poll_once_api_error",
    "poll_api_error",
    "poll_later_error",
    "lifecycle_error",
    "runtime_timeout_with_progress_url",
    "interrupted_with_progress_url",
    "interrupted_before_progress_url",
    "submit_timeout_without_progress_url",
    "submit_failed_without_progress_url",
    "blocked_by_retry_policy",
}
SKIPPED_STATUSES = {
    "skipped_limit",
    "not_simulated",
    "not_submitted_due_to_limit",
    "poll_only_no_progress_url",
    "not_selected_due_to_max_batch_size",
}
OPERATOR_NAMES = {
    "abs",
    "add",
    "and",
    "bucket",
    "decay_linear",
    "divide",
    "equal",
    "greater",
    "if_else",
    "less",
    "log",
    "max",
    "min",
    "multiply",
    "not",
    "or",
    "power",
    "rank",
    "signed_power",
    "sqrt",
    "subtract",
    "ts_arg_max",
    "ts_arg_min",
    "ts_av_diff",
    "ts_backfill",
    "ts_corr",
    "ts_count_nans",
    "ts_covariance",
    "ts_delta",
    "ts_delay",
    "ts_ir",
    "ts_kurtosis",
    "ts_max",
    "ts_mean",
    "ts_min",
    "ts_product",
    "ts_rank",
    "ts_regression",
    "ts_scale",
    "ts_skewness",
    "ts_std_dev",
    "ts_sum",
    "ts_zscore",
    "vec_avg",
    "vec_sum",
}


@dataclass(frozen=True)
class JsonlLoadResult:
    rows: list[dict[str, Any]]
    malformed_lines: int
    files_read: int


def build_template_lab_dashboard(
    *,
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    reports_dir: str | Path = DEFAULT_REPORTS_DIR,
    chunks_dir: str | Path = DEFAULT_CHUNKS_DIR,
    balanced_queue: str | Path = DEFAULT_BALANCED_QUEUE,
    auto_loop_state: str | Path = DEFAULT_AUTO_LOOP_STATE,
    auto_loop_summary: str | Path = DEFAULT_AUTO_LOOP_SUMMARY,
    trusted_result_index: str | Path = DEFAULT_TRUSTED_RESULT_INDEX,
    collision_quarantine: str | Path = DEFAULT_COLLISION_QUARANTINE,
    min_evidence: int = 3,
    generated_at: str | None = None,
) -> dict[str, Any]:
    from template_lab_result_provenance import (
        expression_hash,
        is_row_trusted_for_dashboard,
        load_collision_quarantine,
        load_trusted_result_index,
    )

    results_path = Path(results_dir)
    reports_path = Path(reports_dir)
    chunks_path = Path(chunks_dir)
    balanced_queue_path = Path(balanced_queue)
    generated_at = generated_at or datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    if Path(trusted_result_index) == DEFAULT_TRUSTED_RESULT_INDEX and results_path != DEFAULT_RESULTS_DIR:
        trusted_result_index = results_path.parent / DEFAULT_TRUSTED_RESULT_INDEX.name
    if Path(collision_quarantine) == DEFAULT_COLLISION_QUARANTINE and results_path != DEFAULT_RESULTS_DIR:
        collision_quarantine = results_path.parent / DEFAULT_COLLISION_QUARANTINE.name
    trusted_index = load_trusted_result_index(trusted_result_index)
    quarantine = load_collision_quarantine(collision_quarantine)

    queue_rows_result = _load_queue_metadata(balanced_queue_path, chunks_path)
    result_rows_result = _load_result_rows(results_path)
    quality_rows_result = _load_quality_rows(results_path)
    raw_rows = result_rows_result.rows
    quality_index = _build_quality_index(quality_rows_result.rows)
    queue_index = _build_queue_index(queue_rows_result.rows)
    normalized_rows = [_normalize_result_row(row, queue_index, quality_index) for row in raw_rows]
    for row in normalized_rows:
        row["expression_hash"] = row.get("expression_hash") or expression_hash(row.get("expression"))
        trusted = is_row_trusted_for_dashboard(row, trusted_index)
        row["trusted_for_dashboard"] = trusted
        row["trusted_for_duplicate_exclusion"] = row["expression_hash"] in set(_list(trusted_index.get("trusted_for_duplicate_exclusion")))
        if not trusted:
            row["provenance_status"] = "excluded_by_p9d_quarantine"
        elif not _text(row.get("provenance_status")):
            row["provenance_status"] = "trusted"
    trusted_rows = [row for row in normalized_rows if row.get("trusted_for_dashboard")]
    best_rows = _deduplicate_best_rows(trusted_rows)
    for row in best_rows:
        _ensure_quality(row)

    chunks = _discover_chunks(chunks_path)
    auto_state = _load_json_object(Path(auto_loop_state))
    auto_summary_text = _read_text(Path(auto_loop_summary))
    chunk_summaries = _build_chunk_summaries(best_rows, chunks)
    template_leaderboard = _build_template_leaderboard(best_rows, min_evidence=max(1, min_evidence))
    field_leaderboard = _build_field_or_transform_leaderboard(best_rows, kind="field", min_evidence=max(1, min_evidence))
    transform_leaderboard = _build_field_or_transform_leaderboard(
        best_rows, kind="transform", min_evidence=max(1, min_evidence)
    )
    executive = _build_executive_summary(
        generated_at=generated_at,
        best_rows=best_rows,
        raw_rows=normalized_rows,
        chunks=chunks,
        queue_rows=queue_rows_result.rows,
        auto_state=auto_state,
        chunk_summaries=chunk_summaries,
    )
    executive.update(_provenance_summary(normalized_rows, trusted_rows, trusted_index, quarantine))
    hygiene = _build_hygiene(raw_rows=normalized_rows, best_rows=best_rows, chunks=chunks, reports_dir=reports_path)
    recommendation = _build_recommendation(executive, best_rows, auto_state)
    executive["current_recommended_next_action"] = recommendation["action"]

    return {
        "schema_version": "1.0",
        "generated_at": generated_at,
        "input_status": {
            "result_files_read": result_rows_result.files_read,
            "quality_files_read": quality_rows_result.files_read,
            "queue_metadata_files_read": queue_rows_result.files_read,
            "malformed_lines": (
                result_rows_result.malformed_lines
                + quality_rows_result.malformed_lines
                + queue_rows_result.malformed_lines
            ),
        },
        "executive_summary": executive,
        "current_run_state": _current_run_state(auto_state, auto_summary_text),
        "chunk_summary": chunk_summaries,
        "global_results": best_rows,
        "template_leaderboard": template_leaderboard,
        "field_leaderboard": field_leaderboard,
        "transform_leaderboard": transform_leaderboard,
        "best_worst": _build_best_worst(best_rows),
        "risk_hygiene": hygiene,
        "recommendation": recommendation,
        "assurance": {
            "api_called": False,
            "submit_alpha_called": False,
            "db_modified": False,
            "gui_step4_step5_step6_modified": False,
            "read_only_sidecar_inputs": True,
        },
        "provenance": {
            "trusted_result_index": str(trusted_result_index),
            "collision_quarantine": str(collision_quarantine),
            "provenance_audit_loaded": bool(trusted_index.get("provenance_audit_loaded")),
            "trusted_rows": len(trusted_rows),
            "quarantined_rows": len(normalized_rows) - len(trusted_rows),
        },
    }


def write_dashboard_outputs(
    dashboard: Mapping[str, Any],
    *,
    out_md: str | Path = DEFAULT_OUT_MD,
    out_json: str | Path = DEFAULT_OUT_JSON,
    out_global_csv: str | Path = DEFAULT_OUT_GLOBAL_CSV,
    out_template_csv: str | Path = DEFAULT_OUT_TEMPLATE_CSV,
    out_field_csv: str | Path = DEFAULT_OUT_FIELD_CSV,
    out_transform_csv: str | Path = DEFAULT_OUT_TRANSFORM_CSV,
) -> dict[str, str]:
    paths = {
        "markdown": Path(out_md),
        "json": Path(out_json),
        "global_csv": Path(out_global_csv),
        "template_csv": Path(out_template_csv),
        "field_csv": Path(out_field_csv),
        "transform_csv": Path(out_transform_csv),
    }
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)

    paths["markdown"].write_text(render_markdown_dashboard(dashboard), encoding="utf-8")
    paths["json"].write_text(json.dumps(dashboard, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _write_csv(paths["global_csv"], dashboard.get("global_results", []), GLOBAL_COLUMNS)
    _write_csv(paths["template_csv"], dashboard.get("template_leaderboard", []), TEMPLATE_COLUMNS)
    _write_csv(paths["field_csv"], dashboard.get("field_leaderboard", []), LEADERBOARD_COLUMNS)
    _write_csv(paths["transform_csv"], dashboard.get("transform_leaderboard", []), LEADERBOARD_COLUMNS)
    return {key: str(path) for key, path in paths.items()}


def render_markdown_dashboard(dashboard: Mapping[str, Any]) -> str:
    executive = dashboard.get("executive_summary", {})
    run_state = dashboard.get("current_run_state", {})
    recommendation = dashboard.get("recommendation", {})
    hygiene = dashboard.get("risk_hygiene", {})
    lines = [
        "# Template Lab Mining Dashboard",
        "",
        "## Executive Summary",
        "",
        f"- Generated: {executive.get('generated_at', dashboard.get('generated_at', ''))}",
        f"- Chunks discovered: {executive.get('chunks_discovered', 0)}",
        f"- Chunks processed: {executive.get('chunks_processed', 0)}",
        f"- Total queue rows discovered: {executive.get('total_queue_rows_discovered', 0)}",
        f"- Unique queue_ids observed: {executive.get('total_unique_queue_ids_observed', 0)}",
        f"- Unique alpha_ids observed: {executive.get('total_unique_alpha_ids_observed', 0)}",
        f"- Submit attempts: {executive.get('submit_attempts', 0)}",
        f"- Simulation successes: {executive.get('simulation_successes', 0)}",
        f"- Simulation successes with metrics: {executive.get('simulation_successes_with_metrics', 0)}",
        f"- Pending: {executive.get('pending_count', 0)}",
        f"- Lifecycle retry_or_ignore: {executive.get('lifecycle_retry_or_ignore_count', 0)}",
        f"- Quality rejects: {executive.get('quality_reject_count', 0)}",
        f"- Submit review: {executive.get('submit_review_count', 0)}",
        f"- Unknown review: {executive.get('unknown_review_count', 0)}",
        f"- Completed missing metrics: {executive.get('completed_missing_metrics_count', 0)}",
        f"- Provenance audit loaded: {str(executive.get('provenance_audit_loaded', False)).lower()}",
        f"- Trusted rows: {executive.get('trusted_rows', 0)}",
        f"- Quarantined rows: {executive.get('quarantined_rows', 0)}",
        f"- Collision contaminated rows: {executive.get('collision_contaminated_rows', 0)}",
        f"- Untrusted rows excluded: {executive.get('untrusted_rows_excluded', 0)}",
        f"- Best Sharpe: {_fmt(executive.get('best_sharpe'))}",
        f"- Best Fitness: {_fmt(executive.get('best_fitness'))}",
        f"- Best Returns: {_fmt(executive.get('best_returns'))}",
        f"- Recommendation: {recommendation.get('mode', 'CONTINUE')} - {recommendation.get('action', '')}",
        "",
        "## Current Run State",
        "",
        f"- Current chunk: {run_state.get('current_chunk', '')}",
        f"- Stopped reason: {run_state.get('stopped_reason', '')}",
        f"- Cycles run: {run_state.get('cycles_run', 0)}",
        f"- Submit review count: {run_state.get('submit_review_count', 0)}",
        f"- Unknown review count: {run_state.get('unknown_review_count', 0)}",
        f"- P6 safe to continue: {str(run_state.get('p6_safe_to_continue', False)).lower()}",
        f"- Next command: `{recommendation.get('next_command', '')}`",
        "",
        "## Chunk-Level Summary",
        "",
    ]
    lines.extend(
        _markdown_table(
            dashboard.get("chunk_summary", []),
            [
                "chunk_id",
                "total_rows",
                "submitted",
                "simulated_success",
                "existing_success",
                "pending",
                "lifecycle_failures",
                "quality_reject",
                "submit_review",
                "unknown_review",
                "best_sharpe",
                "best_fitness",
                "best_alpha_id",
                "status",
            ],
            limit=50,
        )
    )
    lines.extend(["", "## Alpha-Level Results", ""])
    lines.extend(_markdown_table(dashboard.get("global_results", []), GLOBAL_COLUMNS, limit=25))
    lines.extend(["", "## Template Leaderboard", ""])
    lines.extend(_markdown_table(dashboard.get("template_leaderboard", []), TEMPLATE_COLUMNS, limit=30))
    lines.extend(["", "## Field Leaderboard", ""])
    lines.extend(_markdown_table(dashboard.get("field_leaderboard", []), LEADERBOARD_COLUMNS, limit=30))
    lines.extend(["", "## Transform And Window Leaderboard", ""])
    lines.extend(_markdown_table(dashboard.get("transform_leaderboard", []), LEADERBOARD_COLUMNS, limit=40))
    lines.extend(["", "## Best / Worst Results", ""])
    for section, rows in dashboard.get("best_worst", {}).items():
        lines.extend([f"### {section.replace('_', ' ').title()}", ""])
        lines.extend(_markdown_table(rows, ["queue_id", "chunk_id", "template_id", "alpha_id", "sharpe", "fitness", "returns", "quality_decision", "quality_reason"], limit=20))
        lines.append("")
    lines.extend(
        [
            "## Risk / Hygiene Checks",
            "",
            f"- Duplicate queue_id count: {hygiene.get('duplicate_queue_id_count', 0)}",
            f"- Duplicate alpha_id count: {hygiene.get('duplicate_alpha_id_count', 0)}",
            f"- Rows with alpha_id but missing metrics: {hygiene.get('rows_with_alpha_id_but_missing_metrics', 0)}",
            f"- Rows missing template_id: {hygiene.get('rows_missing_template_id', 0)}",
            f"- Rows missing candidate_id: {hygiene.get('rows_missing_candidate_id', 0)}",
            f"- Expression-only collision warnings: {hygiene.get('expression_only_collision_warnings', 0)}",
            f"- Existing success skipped missing metrics: {hygiene.get('existing_success_skipped_missing_metrics_count', 0)}",
            f"- Malformed JSON lines skipped: {dashboard.get('input_status', {}).get('malformed_lines', 0)}",
            "",
            "## Recommended Next Action",
            "",
            f"**{recommendation.get('mode', 'CONTINUE')}**: {recommendation.get('action', '')}",
            "",
            f"Next command: `{recommendation.get('next_command', '')}`",
            "",
            "## Assurance",
            "",
            "- Submit Alpha disabled: true",
            "- API called: false",
            "- DB modified: false",
            "- GUI/Step4/Step5/Step6 changed by this tool: false",
        ]
    )
    return "\n".join(lines).rstrip() + "\n"


def parse_expression_fields(expression: str) -> list[str]:
    fields: list[str] = []
    for token in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", expression or ""):
        lower = token.lower()
        if lower in OPERATOR_NAMES or lower in {"nan", "true", "false"}:
            continue
        if lower not in fields:
            fields.append(lower)
    return fields


def parse_expression_transforms(expression: str) -> list[str]:
    transforms: list[str] = []
    for token in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", expression or ""):
        lower = token.lower()
        if lower not in transforms:
            transforms.append(lower)
    return transforms


def parse_expression_windows(expression: str) -> list[str]:
    windows: list[str] = []
    for token in re.findall(r"(?<![A-Za-z_])\b\d+(?:\.\d+)?\b", expression or ""):
        if "." in token:
            continue
        value = f"window_{token}"
        if value not in windows:
            windows.append(value)
    return windows


def _load_result_rows(results_dir: Path) -> JsonlLoadResult:
    rows: list[dict[str, Any]] = []
    malformed = 0
    files_read = 0
    for path in sorted(results_dir.glob("*.jsonl")) if results_dir.exists() else []:
        name = path.name.lower()
        if not name.startswith("template_lab_"):
            continue
        if any(marker in name for marker in DERIVED_RESULT_FILE_MARKERS):
            continue
        loaded = _load_jsonl(path)
        rows.extend(loaded.rows)
        malformed += loaded.malformed_lines
        files_read += loaded.files_read
    return JsonlLoadResult(rows, malformed, files_read)


def _load_quality_rows(results_dir: Path) -> JsonlLoadResult:
    rows: list[dict[str, Any]] = []
    malformed = 0
    files_read = 0
    for path in sorted(results_dir.glob("*.jsonl")) if results_dir.exists() else []:
        name = path.name.lower()
        if not any(marker in name for marker in QUALITY_FILE_MARKERS):
            continue
        loaded = _load_jsonl(path)
        rows.extend(loaded.rows)
        malformed += loaded.malformed_lines
        files_read += loaded.files_read
    return JsonlLoadResult(rows, malformed, files_read)


def _load_queue_metadata(balanced_queue: Path, chunks_dir: Path) -> JsonlLoadResult:
    rows: list[dict[str, Any]] = []
    malformed = 0
    files_read = 0
    for path in [balanced_queue]:
        loaded = _load_jsonl(path)
        rows.extend(loaded.rows)
        malformed += loaded.malformed_lines
        files_read += loaded.files_read
    for path in sorted(chunks_dir.glob("*.jsonl")) if chunks_dir.exists() else []:
        loaded = _load_jsonl(path)
        for row in loaded.rows:
            row.setdefault("chunk_id", _chunk_id_from_path(path))
        rows.extend(loaded.rows)
        malformed += loaded.malformed_lines
        files_read += loaded.files_read
    return JsonlLoadResult(rows, malformed, files_read)


def _load_jsonl(path: Path) -> JsonlLoadResult:
    if not path.exists():
        return JsonlLoadResult([], 0, 0)
    rows: list[dict[str, Any]] = []
    malformed = 0
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                value = json.loads(stripped)
            except json.JSONDecodeError:
                malformed += 1
                continue
            if isinstance(value, dict):
                value["_source_file"] = str(path)
                value["_source_line"] = line_number
                rows.append(value)
            else:
                malformed += 1
    return JsonlLoadResult(rows, malformed, 1)


def _load_json_object(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    return value if isinstance(value, dict) else {}


def _read_text(path: Path) -> str:
    if not path.exists():
        return ""
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return ""


def _build_queue_index(rows: Sequence[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    index: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        queue_id = _text(row.get("queue_id"))
        if queue_id and queue_id not in index:
            index[queue_id] = row
    return index


def _build_quality_index(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for row in rows:
        original = row.get("original_record") if isinstance(row.get("original_record"), dict) else {}
        decision = _text(row.get("gate_decision") or row.get("quality_decision") or row.get("decision"))
        reason = _text(row.get("gate_reason") or row.get("quality_reason") or row.get("reason"))
        if not decision and "submit_review" in _text(row.get("_source_file")).lower():
            decision = "submit_review"
        if not decision:
            continue
        quality = {"quality_decision": decision, "quality_reason": reason}
        for key, value in (
            ("queue", row.get("queue_id") or original.get("queue_id")),
            ("alpha", row.get("alpha_id") or original.get("alpha_id")),
            ("result", row.get("result_id") or original.get("result_id")),
        ):
            text = _text(value)
            if text:
                _store_quality(index, f"{key}:{text}", quality)
    return index


def _store_quality(index: dict[str, dict[str, Any]], key: str, quality: dict[str, Any]) -> None:
    current = index.get(key)
    if current is None or _decision_rank(quality.get("quality_decision")) > _decision_rank(current.get("quality_decision")):
        index[key] = quality


def _normalize_result_row(
    row: Mapping[str, Any],
    queue_index: Mapping[str, Mapping[str, Any]],
    quality_index: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    queue_id = _text(row.get("queue_id"))
    queue = queue_index.get(queue_id, {})
    merged = dict(row)
    for key in ("candidate_id", "template_id", "expression", "chunk_id"):
        if not _text(merged.get(key)) and _text(queue.get(key)):
            merged[key] = queue.get(key)
    if not _text(merged.get("chunk_id")):
        merged["chunk_id"] = _chunk_id_from_path(Path(_text(row.get("_source_file"))))
    bridge_status = _classify_bridge_status(merged)
    quality = _lookup_quality(merged, quality_index)
    normalized = {
        "queue_id": queue_id,
        "chunk_id": _text(merged.get("chunk_id")),
        "candidate_id": _text(merged.get("candidate_id")),
        "template_id": _text(merged.get("template_id")),
        "alpha_id": _text(merged.get("alpha_id")),
        "expression": _text(merged.get("expression")),
        "bridge_status": bridge_status,
        "quality_decision": _text(quality.get("quality_decision")) if quality else "",
        "quality_reason": _text(quality.get("quality_reason")) if quality else "",
        "simulation_status": _text(merged.get("simulation_status")),
        "source_file": _text(merged.get("_source_file")),
        "expression_hash": _text(merged.get("expression_hash")),
        "provenance_status": _text(merged.get("provenance_status")),
        "trusted_for_dashboard": merged.get("trusted_for_dashboard"),
        "trusted_for_duplicate_exclusion": merged.get("trusted_for_duplicate_exclusion"),
        "_source_line": merged.get("_source_line"),
        "_result_id": _text(merged.get("result_id")),
        "_has_progress_url": bool(_text(merged.get("simulation_url") or merged.get("progress_url"))),
    }
    for key in REQUIRED_METRICS + OPTIONAL_METRICS:
        normalized[key] = _number(merged.get(key))
    return normalized


def _lookup_quality(row: Mapping[str, Any], quality_index: Mapping[str, Mapping[str, Any]]) -> Mapping[str, Any]:
    for prefix, value in (
        ("queue", row.get("queue_id")),
        ("alpha", row.get("alpha_id")),
        ("result", row.get("result_id")),
    ):
        text = _text(value)
        if text and f"{prefix}:{text}" in quality_index:
            return quality_index[f"{prefix}:{text}"]
    return {}


def _classify_bridge_status(row: Mapping[str, Any]) -> str:
    bridge_status = _text(row.get("bridge_status")).lower()
    simulation_status = _text(row.get("simulation_status")).lower()
    status = bridge_status or simulation_status or "unknown"
    if status in {"simulation_succeeded", "simulated_success"}:
        return "simulated_success"
    if status in {"skipped_existing_success_with_metrics", "existing_success_skipped_with_metrics"}:
        return "existing_success_skipped_with_metrics"
    if status in {"skipped_existing_success", "existing_success_skipped"}:
        return "existing_success_skipped"
    if "pending" in status and "progress_url" in status:
        return "pending_or_running_with_progress_url"
    if status in PENDING_STATUSES or (status in {"submitted", "running"} and _text(row.get("simulation_url") or row.get("progress_url"))):
        return "pending_or_running_with_progress_url"
    if status in {"completed_missing_metrics", "simulation_completed_missing_metrics", "alpha_details_missing"}:
        return "completed_missing_metrics"
    if status in LIFECYCLE_STATUSES:
        return "poll_later_failed" if "poll" in status else "lifecycle_error"
    if status in SKIPPED_STATUSES:
        return "skipped_limit" if "limit" in status or "batch" in status else status
    return status


def _deduplicate_best_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    best: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = _dedupe_key(row)
        if key not in best or _best_row_score(row) > _best_row_score(best[key]):
            best[key] = dict(row)
    return sorted(best.values(), key=lambda row: (_text(row.get("chunk_id")), _text(row.get("queue_id")), _text(row.get("alpha_id"))))


def _dedupe_key(row: Mapping[str, Any]) -> str:
    queue_id = _text(row.get("queue_id"))
    if queue_id:
        return f"queue:{queue_id}"
    alpha_id = _text(row.get("alpha_id"))
    if alpha_id:
        return f"alpha:{alpha_id}"
    result_id = _text(row.get("_result_id"))
    if result_id:
        return f"result:{result_id}"
    return f"source:{_text(row.get('source_file'))}:{_text(row.get('_source_line'))}"


def _best_row_score(row: Mapping[str, Any]) -> tuple[int, int, int, int]:
    bridge_status = _text(row.get("bridge_status")).lower()
    simulation_status = _text(row.get("simulation_status")).lower()
    metric_count = sum(1 for key in REQUIRED_METRICS if _number(row.get(key)) is not None)
    has_required = int(_has_required_metrics(row))
    if has_required and (simulation_status == "simulation_succeeded" or bridge_status == "simulated_success"):
        status_rank = 700
    elif has_required and bridge_status == "simulated_success":
        status_rank = 690
    elif has_required and bridge_status in {"existing_success_skipped_with_metrics", "skipped_existing_success_with_metrics"}:
        status_rank = 600
    elif bridge_status == "completed_missing_metrics":
        status_rank = 500
    elif bridge_status in PENDING_STATUSES or bridge_status == "pending_or_running_with_progress_url":
        status_rank = 400
    elif bridge_status in {"poll_later_failed", "lifecycle_error"}:
        status_rank = 300
    elif bridge_status in SKIPPED_STATUSES:
        status_rank = 100
    else:
        status_rank = 200
    source_name = Path(_text(row.get("source_file"))).name.lower()
    raw_source_rank = 0 if "normalized_results" in source_name or any(marker in source_name for marker in DERIVED_RESULT_FILE_MARKERS) else 1
    return (status_rank, has_required, metric_count, raw_source_rank)


def _ensure_quality(row: dict[str, Any]) -> None:
    if _text(row.get("quality_decision")):
        return
    bridge_status = _text(row.get("bridge_status")).lower()
    if _has_required_metrics(row):
        sharpe = _number(row.get("sharpe"))
        fitness = _number(row.get("fitness"))
        if sharpe is not None and sharpe < 1.25:
            row["quality_decision"] = "quality_reject"
            row["quality_reason"] = "low_sharpe"
        elif fitness is not None and fitness < 1.0:
            row["quality_decision"] = "quality_reject"
            row["quality_reason"] = "low_fitness"
        else:
            row["quality_decision"] = "submit_review"
            row["quality_reason"] = "passed_hard_gate"
    elif bridge_status in PENDING_STATUSES or bridge_status == "pending_or_running_with_progress_url":
        row["quality_decision"] = "retry_or_ignore"
        row["quality_reason"] = "pending"
    elif bridge_status in {"poll_later_failed", "lifecycle_error"}:
        row["quality_decision"] = "retry_or_ignore"
        row["quality_reason"] = "lifecycle"
    elif _text(row.get("alpha_id")):
        row["quality_decision"] = "retry_or_ignore"
        row["quality_reason"] = "completed_missing_metrics"
    else:
        row["quality_decision"] = "insufficient_data"
        row["quality_reason"] = bridge_status or "missing_result"


def _build_executive_summary(
    *,
    generated_at: str,
    best_rows: Sequence[Mapping[str, Any]],
    raw_rows: Sequence[Mapping[str, Any]],
    chunks: Sequence[Mapping[str, Any]],
    queue_rows: Sequence[Mapping[str, Any]],
    auto_state: Mapping[str, Any],
    chunk_summaries: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    alpha_ids = {_text(row.get("alpha_id")) for row in best_rows if _text(row.get("alpha_id"))}
    queue_ids = {_text(row.get("queue_id")) for row in best_rows if _text(row.get("queue_id"))}
    simulated = [row for row in best_rows if _is_simulated_success(row)]
    simulated_with_metrics = [row for row in simulated if _has_required_metrics(row)]
    pending = [row for row in best_rows if _is_pending(row)]
    submit_attempts = _coerce_int(_nested_get(auto_state, ("totals", "submit_attempts")))
    if submit_attempts == 0:
        submit_attempts = len([row for row in best_rows if _text(row.get("alpha_id")) or row.get("_has_progress_url")])
    return {
        "generated_at": generated_at,
        "chunks_discovered": len(chunks),
        "chunks_processed": len({row.get("chunk_id") for row in best_rows if _text(row.get("chunk_id"))}),
        "total_queue_rows_discovered": len({_text(row.get("queue_id")) for row in queue_rows if _text(row.get("queue_id"))}),
        "total_unique_queue_ids_observed": len(queue_ids),
        "total_unique_alpha_ids_observed": len(alpha_ids),
        "submit_attempts": submit_attempts,
        "simulation_successes": len(simulated),
        "simulation_successes_with_metrics": len(simulated_with_metrics),
        "existing_success_count": len([row for row in best_rows if _is_existing_success(row)]),
        "pending_count": len(pending),
        "lifecycle_retry_or_ignore_count": len(
            [row for row in best_rows if _text(row.get("quality_decision")) == "retry_or_ignore"]
        ),
        "quality_reject_count": len([row for row in best_rows if _text(row.get("quality_decision")) == "quality_reject"]),
        "submit_review_count": len([row for row in best_rows if _text(row.get("quality_decision")) == "submit_review"]),
        "unknown_review_count": len([row for row in best_rows if _text(row.get("quality_decision")) == "unknown_review"]),
        "completed_missing_metrics_count": len([row for row in best_rows if _is_completed_missing_metrics(row)]),
        "best_sharpe": _max_metric(best_rows, "sharpe"),
        "best_fitness": _max_metric(best_rows, "fitness"),
        "best_returns": _max_metric(best_rows, "returns"),
        "current_chunk_status": _current_chunk_status(chunk_summaries, auto_state),
    }


def _provenance_summary(
    raw_rows: Sequence[Mapping[str, Any]],
    trusted_rows: Sequence[Mapping[str, Any]],
    trusted_index: Mapping[str, Any],
    quarantine: Mapping[str, Any],
) -> dict[str, Any]:
    quarantined = len(raw_rows) - len(trusted_rows)
    return {
        "provenance_audit_loaded": bool(trusted_index.get("provenance_audit_loaded")),
        "trusted_rows": len(trusted_rows),
        "quarantined_rows": quarantined,
        "collision_contaminated_rows": len(_list(quarantine.get("contaminated_result_rows"))),
        "untrusted_rows_excluded": quarantined,
        "provenance_warning": "" if trusted_index.get("provenance_audit_loaded") else _text(trusted_index.get("warning")) or "trusted_result_index_missing",
    }


def _current_run_state(auto_state: Mapping[str, Any], auto_summary_text: str) -> dict[str, Any]:
    totals = auto_state.get("totals") if isinstance(auto_state.get("totals"), dict) else {}
    submit_review = _coerce_int(totals.get("submit_review_count") or auto_state.get("submit_review_count"))
    unknown_review = _coerce_int(totals.get("unknown_review_count") or auto_state.get("unknown_review_count"))
    return {
        "current_chunk": _text(auto_state.get("current_chunk")),
        "stopped_reason": _text(auto_state.get("stopped_reason")),
        "cycles_run": _coerce_int(auto_state.get("cycles_run")),
        "submit_review_count": submit_review,
        "unknown_review_count": unknown_review,
        "next_recommended_command": _extract_next_command(auto_summary_text),
        "p6_safe_to_continue": submit_review == 0 and unknown_review == 0,
    }


def _build_chunk_summaries(best_rows: Sequence[Mapping[str, Any]], chunks: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in best_rows:
        grouped[_text(row.get("chunk_id")) or "unknown"].append(row)
    for chunk in chunks:
        grouped.setdefault(_text(chunk.get("chunk_id")), [])
    summaries: list[dict[str, Any]] = []
    for chunk_id, rows in sorted(grouped.items()):
        best = _best_by_metric(rows, "sharpe")
        submit_review = len([row for row in rows if _text(row.get("quality_decision")) == "submit_review"])
        unknown_review = len([row for row in rows if _text(row.get("quality_decision")) == "unknown_review"])
        pending = len([row for row in rows if _is_pending(row)])
        missing = len([row for row in rows if _is_completed_missing_metrics(row)])
        status = "needs_attention" if submit_review or unknown_review or missing else "pending" if pending else "complete"
        summaries.append(
            {
                "chunk_id": chunk_id,
                "total_rows": len(rows),
                "submitted": len([row for row in rows if _text(row.get("alpha_id")) or row.get("_has_progress_url")]),
                "simulated_success": len([row for row in rows if _is_simulated_success(row)]),
                "existing_success": len([row for row in rows if _is_existing_success(row)]),
                "pending": pending,
                "lifecycle_failures": len([row for row in rows if _text(row.get("bridge_status")) in {"poll_later_failed", "lifecycle_error"}]),
                "quality_reject": len([row for row in rows if _text(row.get("quality_decision")) == "quality_reject"]),
                "submit_review": submit_review,
                "unknown_review": unknown_review,
                "best_sharpe": _metric(best, "sharpe") if best else None,
                "best_fitness": _metric(best, "fitness") if best else None,
                "best_alpha_id": _text(best.get("alpha_id")) if best else "",
                "status": status,
            }
        )
    return summaries


def _build_template_leaderboard(rows: Sequence[Mapping[str, Any]], *, min_evidence: int) -> list[dict[str, Any]]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[_text(row.get("template_id")) or "missing_template_id"].append(row)
    leaderboard: list[dict[str, Any]] = []
    for template_id, group in grouped.items():
        sharpe_values = _metric_values(group, "sharpe")
        fitness_values = _metric_values(group, "fitness")
        evidence_count = len([row for row in group if _has_required_metrics(row)])
        quality_reject = len([row for row in group if _text(row.get("quality_decision")) == "quality_reject"])
        submit_review = len([row for row in group if _text(row.get("quality_decision")) == "submit_review"])
        pending = len([row for row in group if _is_pending(row)])
        low_sharpe = len([row for row in group if _text(row.get("quality_reason")) == "low_sharpe"])
        confidence = round(min(1.0, evidence_count / max(1, min_evidence)), 4)
        recommendation = _template_recommendation(
            evidence_count=evidence_count,
            min_evidence=min_evidence,
            mean_sharpe=_safe_mean(sharpe_values),
            submit_review=submit_review,
            low_sharpe_rate=_rate(low_sharpe, evidence_count),
        )
        leaderboard.append(
            {
                "template_id": template_id,
                "total_candidates_observed": len(group),
                "simulated_success_count": len([row for row in group if _is_simulated_success(row)]),
                "quality_reject_count": quality_reject,
                "submit_review_count": submit_review,
                "lifecycle_neutral_count": len([row for row in group if _text(row.get("quality_decision")) == "retry_or_ignore"]),
                "mean_sharpe": _safe_mean(sharpe_values),
                "median_sharpe": _safe_median(sharpe_values),
                "max_sharpe": max(sharpe_values) if sharpe_values else None,
                "mean_fitness": _safe_mean(fitness_values),
                "median_fitness": _safe_median(fitness_values),
                "max_fitness": max(fitness_values) if fitness_values else None,
                "positive_sharpe_rate": _rate(len([value for value in sharpe_values if value > 0]), len(sharpe_values)),
                "positive_fitness_rate": _rate(len([value for value in fitness_values if value > 0]), len(fitness_values)),
                "low_sharpe_rate": _rate(low_sharpe, evidence_count),
                "pending_count": pending,
                "evidence_count": evidence_count,
                "confidence_score": confidence,
                "recommendation": recommendation,
            }
        )
    return sorted(
        leaderboard,
        key=lambda row: (
            _number(row.get("confidence_score")) or 0,
            _number(row.get("max_sharpe")) if _number(row.get("max_sharpe")) is not None else -999,
            _number(row.get("mean_sharpe")) if _number(row.get("mean_sharpe")) is not None else -999,
        ),
        reverse=True,
    )


def _build_field_or_transform_leaderboard(
    rows: Sequence[Mapping[str, Any]], *, kind: str, min_evidence: int
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        expression = _text(row.get("expression"))
        if kind == "field":
            names = parse_expression_fields(expression)
            for name in names:
                grouped[("field", name)].append(row)
        else:
            for name in parse_expression_transforms(expression):
                grouped[("transform", name)].append(row)
            for name in parse_expression_windows(expression):
                grouped[("window", name)].append(row)
    leaderboard: list[dict[str, Any]] = []
    for (entry_kind, name), group in grouped.items():
        sharpe_values = _metric_values(group, "sharpe")
        fitness_values = _metric_values(group, "fitness")
        best = _best_by_metric(group, "sharpe")
        samples = len([row for row in group if _has_required_metrics(row)])
        mean_sharpe = _safe_mean(sharpe_values)
        recommendation = _signal_recommendation(samples=samples, min_evidence=min_evidence, mean_sharpe=mean_sharpe)
        leaderboard.append(
            {
                "kind": entry_kind,
                "name": name,
                "samples": samples,
                "mean_sharpe": mean_sharpe,
                "max_sharpe": max(sharpe_values) if sharpe_values else None,
                "mean_fitness": _safe_mean(fitness_values),
                "max_fitness": max(fitness_values) if fitness_values else None,
                "quality_reject_count": len([row for row in group if _text(row.get("quality_decision")) == "quality_reject"]),
                "submit_review_count": len([row for row in group if _text(row.get("quality_decision")) == "submit_review"]),
                "best_queue_id": _text(best.get("queue_id")) if best else "",
                "best_expression": _text(best.get("expression")) if best else "",
                "recommendation": recommendation,
            }
        )
    return sorted(
        leaderboard,
        key=lambda row: (
            _coerce_int(row.get("samples")),
            _number(row.get("max_sharpe")) if _number(row.get("max_sharpe")) is not None else -999,
            _number(row.get("mean_sharpe")) if _number(row.get("mean_sharpe")) is not None else -999,
        ),
        reverse=True,
    )


def _build_best_worst(rows: Sequence[Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    metric_rows = [row for row in rows if _number(row.get("sharpe")) is not None or _number(row.get("fitness")) is not None]
    return {
        "top_by_sharpe": _project_rows(sorted(metric_rows, key=lambda row: _metric_sort(row, "sharpe"), reverse=True)[:20]),
        "top_by_fitness": _project_rows(sorted(metric_rows, key=lambda row: _metric_sort(row, "fitness"), reverse=True)[:20]),
        "top_by_returns": _project_rows(sorted(metric_rows, key=lambda row: _metric_sort(row, "returns"), reverse=True)[:20]),
        "worst_by_sharpe": _project_rows(sorted(metric_rows, key=lambda row: _metric_sort(row, "sharpe"))[:20]),
        "submit_review_rows": _project_rows([row for row in rows if _text(row.get("quality_decision")) == "submit_review"]),
        "unknown_review_rows": _project_rows([row for row in rows if _text(row.get("quality_decision")) == "unknown_review"]),
        "completed_missing_metrics_rows": _project_rows([row for row in rows if _is_completed_missing_metrics(row)]),
        "pending_rows": _project_rows([row for row in rows if _is_pending(row)]),
    }


def _build_hygiene(
    *, raw_rows: Sequence[Mapping[str, Any]], best_rows: Sequence[Mapping[str, Any]], chunks: Sequence[Mapping[str, Any]], reports_dir: Path
) -> dict[str, Any]:
    queue_counts = Counter(_text(row.get("queue_id")) for row in raw_rows if _text(row.get("queue_id")))
    alpha_counts = Counter(_text(row.get("alpha_id")) for row in raw_rows if _text(row.get("alpha_id")))
    expression_groups: dict[str, set[str]] = defaultdict(set)
    for row in best_rows:
        expression = _text(row.get("expression"))
        queue_id = _text(row.get("queue_id"))
        if expression and queue_id:
            expression_groups[_normalize_expression(expression)].add(queue_id)
    stale_or_missing_reports = []
    for chunk in chunks:
        chunk_id = _text(chunk.get("chunk_id"))
        if chunk_id and not list(reports_dir.glob(f"template_lab_result_bridge_summary_chunk_{chunk_id}_p5h.md")):
            stale_or_missing_reports.append(chunk_id)
    return {
        "duplicate_queue_id_count": len([key for key, count in queue_counts.items() if count > 1]),
        "duplicate_alpha_id_count": len([key for key, count in alpha_counts.items() if count > 1]),
        "rows_with_alpha_id_but_missing_metrics": len(
            [row for row in best_rows if _text(row.get("alpha_id")) and not _has_required_metrics(row)]
        ),
        "rows_missing_template_id": len([row for row in best_rows if not _text(row.get("template_id"))]),
        "rows_missing_candidate_id": len([row for row in best_rows if not _text(row.get("candidate_id"))]),
        "expression_only_collision_warnings": len([queues for queues in expression_groups.values() if len(queues) > 1]),
        "expression_only_collision_examples": [
            {"expression": expr, "queue_ids": sorted(queues)}
            for expr, queues in expression_groups.items()
            if len(queues) > 1
        ][:20],
        "pending_too_long_candidates": 0,
        "existing_success_skipped_missing_metrics_count": len(
            [
                row
                for row in best_rows
                if _text(row.get("bridge_status")) in {"existing_success_skipped", "skipped_existing_success"}
                and not _has_required_metrics(row)
            ]
        ),
        "stale_or_missing_chunk_reports": stale_or_missing_reports,
    }


def _build_recommendation(
    executive: Mapping[str, Any], best_rows: Sequence[Mapping[str, Any]], auto_state: Mapping[str, Any]
) -> dict[str, str]:
    current_chunk = _text(auto_state.get("current_chunk")) or _first_pending_chunk(best_rows) or _next_chunk_from_rows(best_rows)
    command = (
        "python generation_two\\tools\\run_template_lab_auto_loop.py "
        "--queue-dir generation_two\\memory\\template_lab_balanced_chunks "
        f"--start-chunk {current_chunk or 'balanced_0001'} "
        "--max-chunks 1 --max-cycles 3 --max-submit-per-cycle 2 --max-poll-per-cycle 5 "
        "--sleep-seconds 120 --stop-on-submit-review --execute --verbose"
    )
    if _coerce_int(executive.get("submit_review_count")) > 0:
        return {"mode": "STOP", "action": "Stop because submit_review exists; manually inspect submit review rows.", "next_command": ""}
    if _coerce_int(executive.get("unknown_review_count")) > 0:
        return {"mode": "STOP", "action": "Stop because unknown_review exists; inspect unsupported statuses.", "next_command": ""}
    if _coerce_int(executive.get("completed_missing_metrics_count")) > 0:
        missing_rows = [row for row in best_rows if _is_completed_missing_metrics(row)]
        ids = ", ".join(_text(row.get("queue_id")) for row in missing_rows)[:300]
        chunk = _text(missing_rows[0].get("chunk_id")) if missing_rows else current_chunk
        fetch_command = (
            "python generation_two\\tools\\run_template_lab_batch_cycle.py "
            f"--chunk-id {chunk or current_chunk or 'balanced_0001'} "
            "--fetch-missing-alpha-details --max-poll 5 --verbose"
        )
        return {
            "mode": "CONTINUE",
            "action": f"Run fetch-missing-alpha-details for completed rows missing metrics: {ids}",
            "next_command": fetch_command,
        }
    if _coerce_int(executive.get("pending_count")) > 0:
        return {"mode": "CONTINUE", "action": f"Continue P6 polling from {current_chunk}.", "next_command": command}
    return {"mode": "CONTINUE", "action": f"Continue P6 from {current_chunk or 'the next balanced chunk'}.", "next_command": command}


def _discover_chunks(chunks_dir: Path) -> list[dict[str, Any]]:
    chunks = []
    for path in sorted(chunks_dir.glob("template_lab_balanced_chunk_*.jsonl")) if chunks_dir.exists() else []:
        chunks.append({"chunk_id": _chunk_id_from_path(path), "path": str(path)})
    return chunks


def _chunk_id_from_path(path: Path) -> str:
    text = str(path)
    match = re.search(r"chunk_(balanced_\d+)_p5h", text)
    if match:
        return match.group(1)
    match = re.search(r"template_lab_balanced_chunk_(\d+)\.jsonl", text)
    if match:
        return f"balanced_{int(match.group(1)):04d}"
    match = re.search(r"chunk_(balanced_\d+)", text)
    if match:
        return match.group(1)
    return ""


def _is_simulated_success(row: Mapping[str, Any]) -> bool:
    return _text(row.get("simulation_status")).lower() == "simulation_succeeded" or _text(row.get("bridge_status")).lower() == "simulated_success"


def _is_existing_success(row: Mapping[str, Any]) -> bool:
    return _text(row.get("bridge_status")).lower() in {
        "existing_success_skipped",
        "existing_success_skipped_with_metrics",
        "skipped_existing_success",
        "skipped_existing_success_with_metrics",
    }


def _is_pending(row: Mapping[str, Any]) -> bool:
    return _text(row.get("bridge_status")).lower() in PENDING_STATUSES or _text(row.get("bridge_status")).lower() == "pending_or_running_with_progress_url"


def _is_completed_missing_metrics(row: Mapping[str, Any]) -> bool:
    return _text(row.get("bridge_status")).lower() == "completed_missing_metrics" or (
        bool(_text(row.get("alpha_id"))) and not _has_required_metrics(row)
    )


def _has_required_metrics(row: Mapping[str, Any]) -> bool:
    return all(_number(row.get(key)) is not None for key in REQUIRED_METRICS)


def _metric(row: Mapping[str, Any], key: str) -> float | None:
    return _number(row.get(key))


def _metric_values(rows: Iterable[Mapping[str, Any]], key: str) -> list[float]:
    return [value for value in (_number(row.get(key)) for row in rows) if value is not None]


def _max_metric(rows: Iterable[Mapping[str, Any]], key: str) -> float | None:
    values = _metric_values(rows, key)
    return max(values) if values else None


def _best_by_metric(rows: Iterable[Mapping[str, Any]], key: str) -> Mapping[str, Any] | None:
    candidates = [row for row in rows if _number(row.get(key)) is not None]
    if not candidates:
        return None
    return max(candidates, key=lambda row: _number(row.get(key)) or -999.0)


def _metric_sort(row: Mapping[str, Any], key: str) -> float:
    value = _number(row.get(key))
    return value if value is not None else -999.0


def _safe_mean(values: Sequence[float]) -> float | None:
    return round(mean(values), 6) if values else None


def _safe_median(values: Sequence[float]) -> float | None:
    return round(median(values), 6) if values else None


def _rate(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return round(numerator / denominator, 6)


def _template_recommendation(
    *, evidence_count: int, min_evidence: int, mean_sharpe: float | None, submit_review: int, low_sharpe_rate: float | None
) -> str:
    if evidence_count < min_evidence:
        return "insufficient_evidence"
    if submit_review > 0:
        return "promote"
    if low_sharpe_rate is not None and low_sharpe_rate >= 0.8:
        return "retire_candidate"
    if mean_sharpe is not None and mean_sharpe < 0.2:
        return "cool_down"
    return "keep_testing"


def _signal_recommendation(*, samples: int, min_evidence: int, mean_sharpe: float | None) -> str:
    if samples < min_evidence:
        return "insufficient_evidence"
    if mean_sharpe is not None and mean_sharpe >= 0.7:
        return "promote"
    if mean_sharpe is not None and mean_sharpe < 0.2:
        return "cool_down"
    return "keep_testing"


def _project_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    keys = ["queue_id", "chunk_id", "template_id", "alpha_id", "sharpe", "fitness", "returns", "quality_decision", "quality_reason", "bridge_status"]
    return [{key: row.get(key) for key in keys} for row in rows]


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_value(row.get(key)) for key in columns})


def _markdown_table(rows: Sequence[Mapping[str, Any]], columns: Sequence[str], *, limit: int) -> list[str]:
    if not rows:
        return ["No rows."]
    shown = list(rows[:limit])
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in shown:
        lines.append("| " + " | ".join(_md_value(row.get(column)) for column in columns) + " |")
    if len(rows) > limit:
        lines.append(f"Showing {limit} of {len(rows)} rows.")
    return lines


def _md_value(value: Any) -> str:
    text = _fmt(value)
    return text.replace("|", "\\|").replace("\n", " ")[:160]


def _fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True)
    return value


def _list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def _text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.lower() in {"none", "null", "nan"} else text


def _number(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = _text(value)
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _coerce_int(value: Any) -> int:
    number = _number(value)
    return int(number) if number is not None else 0


def _decision_rank(value: Any) -> int:
    decision = _text(value)
    return {
        "submit_review": 5,
        "unknown_review": 4,
        "quality_reject": 3,
        "retry_or_ignore": 2,
        "insufficient_data": 1,
    }.get(decision, 0)


def _nested_get(mapping: Mapping[str, Any], path: Sequence[str]) -> Any:
    current: Any = mapping
    for key in path:
        if not isinstance(current, Mapping):
            return None
        current = current.get(key)
    return current


def _current_chunk_status(chunk_summaries: Sequence[Mapping[str, Any]], auto_state: Mapping[str, Any]) -> str:
    current_chunk = _text(auto_state.get("current_chunk"))
    for row in chunk_summaries:
        if _text(row.get("chunk_id")) == current_chunk:
            return _text(row.get("status"))
    return _text(chunk_summaries[-1].get("status")) if chunk_summaries else "unknown"


def _extract_next_command(summary_text: str) -> str:
    match = re.search(r"`(python\s+generation_two\\tools\\run_template_lab_auto_loop\.py[^`]+)`", summary_text or "")
    return match.group(1) if match else ""


def _first_pending_chunk(rows: Sequence[Mapping[str, Any]]) -> str:
    pending = [_text(row.get("chunk_id")) for row in rows if _is_pending(row) and _text(row.get("chunk_id"))]
    return sorted(pending)[0] if pending else ""


def _next_chunk_from_rows(rows: Sequence[Mapping[str, Any]]) -> str:
    chunk_numbers = []
    for row in rows:
        match = re.match(r"balanced_(\d+)", _text(row.get("chunk_id")))
        if match:
            chunk_numbers.append(int(match.group(1)))
    if not chunk_numbers:
        return ""
    return f"balanced_{max(chunk_numbers) + 1:04d}"


def _normalize_expression(expression: str) -> str:
    return re.sub(r"\s+", "", expression or "").lower()
