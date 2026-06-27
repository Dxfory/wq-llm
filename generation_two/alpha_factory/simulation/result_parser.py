"""Parse local simulation result exports for Alpha Factory Phase 4."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from generation_two.alpha_factory.common import (
    CONFIG_DIR,
    RAW_CANDIDATE_POOL_PATH,
    SIMULATION_QUEUE_PATH,
    expression_hash,
    is_completed_record,
    is_timeout_record,
    normalize_expression,
    parse_simple_yaml,
    read_jsonl,
    stable_hash,
)
from generation_two.alpha_factory.validation.brain_compliance import compliance_report
from generation_two.alpha_factory.validation.expression_validator import validate_expression


METRIC_NAMES = ("sharpe", "fitness", "returns", "turnover", "drawdown", "margin", "long_count", "short_count")


def parse_result_files(paths: Iterable[Path], imported_at: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return normalized result rows and input status rows.

    The parser accepts JSON, JSONL, and CSV exports. It never calls external
    services; it only reads files supplied by the caller.
    """

    queue_index = _load_queue_index()
    rows: list[dict[str, Any]] = []
    input_status: list[dict[str, Any]] = []
    timeout_seen: Counter[str] = Counter()
    for path in paths:
        records, malformed = _read_records(path)
        status = "ok" if path.exists() else "missing"
        input_status.append(
            {"path": str(path), "status": status, "record_count": len(records), "malformed_records": malformed}
        )
        for record in records:
            timeout_key = _timeout_key(record, queue_index)
            retry_count = _retry_count(record, path, timeout_seen[timeout_key])
            if is_timeout_record(record):
                timeout_seen[timeout_key] += 1
            normalized = normalize_result_record(record, imported_at, queue_index, str(path), retry_count)
            if normalized is not None:
                rows.append(normalized)
            else:
                input_status[-1]["malformed_records"] += 1
    return rows, input_status


def normalize_result_record(
    record: dict[str, Any],
    imported_at: str,
    queue_index: dict[str, dict[str, Any]] | None = None,
    source_file: str = "",
    retry_count: int = 0,
) -> dict[str, Any] | None:
    if not isinstance(record, dict):
        return None
    queue_index = queue_index or {}
    match = _matching_queue_record(record, queue_index)
    merged = {**match, **record}
    expression = str(merged.get("expression") or "")
    if not expression:
        return None

    validation = validate_expression(expression)
    metrics = _extract_metrics(merged)
    status = _result_status(merged, metrics, retry_count)
    result_id = _result_id(merged, expression, metrics, status)
    raw_result_summary = _dict_value(merged.get("raw_result_summary"))
    classification = _validated_factor_classification(merged, metrics, status)
    candidate_id = (
        merged.get("candidate_id")
        or merged.get("source_candidate_id")
        or merged.get("queue_id")
        or expression_hash(expression)
    )
    normalized = {
        "result_id": merged.get("result_id") or result_id,
        "candidate_id": candidate_id,
        "imported_at": imported_at,
        "source_file": source_file,
        "source": merged.get("source") or "local_simulation_result_import",
        "queue_id": merged.get("queue_id") or "",
        "safe_queue_id": merged.get("safe_queue_id") or "",
        "source_candidate_id": merged.get("source_candidate_id") or merged.get("candidate_id") or "",
        "alpha_id": merged.get("alpha_id") or merged.get("id") or "",
        "source_alpha_id": merged.get("source_alpha_id") or "",
        "field": merged.get("field") or (validation.fields[0] if validation.fields else ""),
        "field_family": merged.get("field_family") or "unknown",
        "expression": expression,
        "expression_hash": expression_hash(expression),
        "normalized_expression": normalize_expression(expression),
        "expression_family": merged.get("expression_family") or "",
        "parameter_signature": merged.get("parameter_signature") or "",
        "settings": _settings_value(merged, raw_result_summary),
        "operators": validation.operators,
        "fields": validation.fields,
        "lookbacks": validation.lookbacks,
        "expression_valid": validation.is_valid,
        "validation_reasons": validation.reasons,
        "simulation_status": status,
        "source_simulation_status": merged.get("simulation_status") or merged.get("result_status") or merged.get("status") or "",
        "result_status": status,
        "is_completed": status == "completed",
        "is_timeout": status in {"pending_timeout", "timeout_final"},
        "retry_count": retry_count if status in {"pending_timeout", "timeout_final"} else _retry_count(merged, Path(source_file), 0),
        "factor_classification": classification,
        "classification_reason": _classification_reason(classification),
        "error_message": merged.get("error_message") or merged.get("message") or merged.get("error") or "",
        "raw_result_summary": raw_result_summary,
        "auto_submit_allowed": False,
        "submit_ready": False,
        "submitted_alpha": False,
        "manual_review_required_before_submit": True,
    }
    normalized.update(metrics)
    return normalized


def _read_records(path: Path) -> tuple[list[dict[str, Any]], int]:
    if not path.exists():
        return [], 0
    if path.suffix.lower() == ".jsonl":
        return read_jsonl(path)
    if path.suffix.lower() == ".csv":
        return _read_csv(path)
    return _read_json(path)


def _read_json(path: Path) -> tuple[list[dict[str, Any]], int]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return [], 1
    if isinstance(payload, list):
        records = [item for item in payload if isinstance(item, dict)]
        return records, len(payload) - len(records)
    if isinstance(payload, dict):
        for key in ("results", "simulation_results", "records", "data"):
            values = payload.get(key)
            if isinstance(values, list):
                records = [item for item in values if isinstance(item, dict)]
                return records, len(values) - len(records)
        return [payload], 0
    return [], 1


def _read_csv(path: Path) -> tuple[list[dict[str, Any]], int]:
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            return [dict(row) for row in csv.DictReader(handle)], 0
    except csv.Error:
        return [], 1


def _load_queue_index() -> dict[str, dict[str, Any]]:
    queue, _ = read_jsonl(SIMULATION_QUEUE_PATH)
    raw, _ = read_jsonl(RAW_CANDIDATE_POOL_PATH)
    index: dict[str, dict[str, Any]] = {}
    for item in queue + raw:
        for key in _index_keys(item):
            index.setdefault(key, item)
    return index


def _matching_queue_record(record: dict[str, Any], index: dict[str, dict[str, Any]]) -> dict[str, Any]:
    for key in _index_keys(record):
        if key in index:
            return index[key]
    return {}


def _index_keys(record: dict[str, Any]) -> list[str]:
    keys: list[str] = []
    for name in ("queue_id", "source_candidate_id", "candidate_id"):
        value = str(record.get(name) or "")
        if value:
            keys.append(f"{name}:{value}")
    expression = str(record.get("expression") or "")
    if expression:
        keys.append(f"expression:{expression_hash(expression)}")
    return keys


def _extract_metrics(record: dict[str, Any]) -> dict[str, float | None]:
    source = record.get("metrics")
    if not isinstance(source, dict):
        source = record.get("is")
    if not isinstance(source, dict):
        source = record

    metrics: dict[str, float | None] = {}
    aliases = {
        "long_count": ("long_count", "longCount", "long"),
        "short_count": ("short_count", "shortCount", "short"),
    }
    for name in METRIC_NAMES:
        value = None
        for key in aliases.get(name, (name,)):
            if key in source:
                value = source.get(key)
                break
            if key in record:
                value = record.get(key)
                break
        metrics[name] = _to_float(value)

    if is_timeout_record(record):
        for name in METRIC_NAMES:
            metrics[name] = None
    return metrics


def _result_status(record: dict[str, Any], metrics: dict[str, float | None], retry_count: int = 0) -> str:
    if is_timeout_record(record):
        return "timeout_final" if retry_count > 0 else "pending_timeout"
    raw_status = str(record.get("simulation_status") or record.get("result_status") or record.get("status") or "").lower()
    if raw_status in {"completed", "success", "simulation_succeeded", "passed"} or is_completed_record(record):
        return "completed"
    if metrics.get("sharpe") is not None or metrics.get("fitness") is not None:
        return "completed"
    if any(token in raw_status for token in ("fail", "error", "reject")):
        return "failed"
    return raw_status or "unknown"


def _result_id(record: dict[str, Any], expression: str, metrics: dict[str, float | None], status: str) -> str:
    basis = "|".join(
        [
            str(record.get("queue_id") or ""),
            str(record.get("source_candidate_id") or record.get("candidate_id") or ""),
            str(record.get("alpha_id") or record.get("id") or ""),
            normalize_expression(expression),
            status,
            json.dumps(metrics, sort_keys=True, separators=(",", ":")),
        ]
    )
    return stable_hash(basis, "simr_")


def _to_float(value: Any) -> float | None:
    if value in ("", None):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _dict_value(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _settings_value(record: dict[str, Any], raw_result_summary: dict[str, Any]) -> dict[str, Any]:
    settings = _dict_value(record.get("settings"))
    if settings:
        return settings
    raw_settings = raw_result_summary.get("settings")
    return raw_settings if isinstance(raw_settings, dict) else {}


def _timeout_key(record: dict[str, Any], queue_index: dict[str, dict[str, Any]]) -> str:
    match = _matching_queue_record(record, queue_index)
    merged = {**match, **record}
    for name in ("safe_queue_id", "queue_id", "candidate_id", "source_candidate_id", "alpha_id", "id"):
        value = str(merged.get(name) or "")
        if value:
            return f"{name}:{value}"
    expression = str(merged.get("expression") or "")
    return f"expression:{expression_hash(expression)}" if expression else stable_hash(json.dumps(merged, sort_keys=True))


def _retry_count(record: dict[str, Any], path: Path, seen_count: int) -> int:
    for name in ("retry_count", "attempt", "attempt_count", "simulation_attempt"):
        value = _to_float(record.get(name))
        if value is not None:
            return max(int(value), seen_count)
    text = " ".join(
        [
            str(path).lower(),
            str(record.get("final_status") or "").lower(),
            str(record.get("classification") or "").lower(),
            " ".join(str(item).lower() for item in record.get("classification_reasons", []) if item is not None)
            if isinstance(record.get("classification_reasons"), list)
            else "",
        ]
    )
    if any(token in text for token in ("retry_once", "timeout_final", "failed_timeout_final")):
        return max(1, seen_count)
    return seen_count


def _validated_factor_classification(
    record: dict[str, Any],
    metrics: dict[str, float | None],
    status: str,
) -> str:
    if status == "pending_timeout":
        return "timeout_retry"
    if status == "timeout_final":
        return "timeout_final"
    if status != "completed":
        return "not_completed"

    sharpe = metrics.get("sharpe")
    fitness = metrics.get("fitness")
    returns = metrics.get("returns")
    margin = metrics.get("margin")
    turnover = metrics.get("turnover")
    if sharpe is not None and fitness is not None and sharpe < 0 and fitness < 0:
        return "reject"

    report_record = {**record, **metrics}
    if compliance_report(report_record)["submit_shortlist_eligible"]:
        return "submit_candidate"

    is_promising = (
        sharpe is not None
        and fitness is not None
        and returns is not None
        and margin is not None
        and sharpe >= 0.7
        and fitness > 0
        and returns > 0
        and margin > 0
    )
    if is_promising:
        thresholds = parse_simple_yaml(CONFIG_DIR / "thresholds.yaml").get("validated_pool", {})
        high_turnover = float(thresholds.get("high_turnover", 0.7)) if isinstance(thresholds, dict) else 0.7
        if turnover is not None and turnover > high_turnover:
            return "promising_high_turnover"
        return "promising"
    return "weak"


def _classification_reason(classification: str) -> str:
    return {
        "reject": "reject_completed_worse",
        "timeout_retry": "simulation_stale_timeout_retry",
        "timeout_final": "simulation_stale_timeout_final",
        "submit_candidate": "passes_brain_submit_rules",
        "promising_high_turnover": "promising_metrics_high_turnover",
        "promising": "promising_metrics",
        "weak": "completed_below_promising_threshold",
        "not_completed": "not_completed_no_performance_metrics",
    }.get(classification, "")
