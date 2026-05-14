"""Submission and simulation feedback classification helpers."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence


LABELS = {
    "low_sharpe",
    "low_fitness",
    "high_self_correlation",
    "high_production_correlation",
    "high_turnover",
    "low_turnover",
    "weight_concentration",
    "low_subuniverse",
    "runtime_timeout",
    "submit_failed",
    "api_rate_limit",
    "concurrent_simulation_limit",
    "invalid_expression",
    "unknown_operator",
    "placeholder_unreplaced",
    "malformed_expression",
    "event_field_rejected",
    "unknown",
}

EMIT_CHECK_RESULTS = {"FAIL", "ERROR", "WARNING"}
IGNORE_CHECK_RESULTS = {"PASS", "PENDING", "UNKNOWN"}

SEVERITY_BY_LABEL = {
    "low_sharpe": "warning",
    "low_fitness": "warning",
    "high_self_correlation": "warning",
    "high_production_correlation": "warning",
    "high_turnover": "warning",
    "low_turnover": "warning",
    "weight_concentration": "warning",
    "low_subuniverse": "warning",
    "runtime_timeout": "error",
    "submit_failed": "error",
    "api_rate_limit": "error",
    "concurrent_simulation_limit": "error",
    "invalid_expression": "error",
    "unknown_operator": "error",
    "placeholder_unreplaced": "error",
    "malformed_expression": "error",
    "event_field_rejected": "error",
    "unknown": "info",
}

RECOMMENDED_FIX = {
    "low_sharpe": "change field family, change direction, reduce weak patterns",
    "low_fitness": "reduce turnover, smooth signal, test decay/truncation",
    "high_self_correlation": "use different field family, change neutralization/decay, use A-B correlation breaker",
    "high_production_correlation": "use different data family, change output distribution, test settings variant",
    "high_turnover": "increase lookback, add smoothing, test higher decay",
    "low_turnover": "reduce lookback, use delta/rank variation, avoid static value exposure",
    "weight_concentration": "use rank/scale/winsorize/neutralization",
    "low_subuniverse": "broaden coverage, avoid sparse fields, test different universe or field family",
    "runtime_timeout": "reduce heavy operators, reduce expression complexity",
    "submit_failed": "reduce concurrency or retry later",
    "api_rate_limit": "reduce concurrency or retry later",
    "concurrent_simulation_limit": "reduce concurrency or retry later",
    "invalid_expression": "fix generator safety gate",
    "unknown_operator": "fix generator safety gate",
    "placeholder_unreplaced": "fix generator safety gate",
    "malformed_expression": "fix generator safety gate",
    "event_field_rejected": "improve event-field filter",
    "unknown": "store raw message for later manual review",
}

SUSPECTED_CAUSE = {
    "low_sharpe": "signal direction or economic pattern underperformed",
    "low_fitness": "fitness failed due to turnover, instability, or weak risk-adjusted returns",
    "high_self_correlation": "candidate is too similar to the user's existing alpha pool",
    "high_production_correlation": "candidate is too similar to production alphas",
    "high_turnover": "signal changes positions too quickly",
    "low_turnover": "signal may be too static or slow-moving",
    "weight_concentration": "weights are too concentrated in a small set of instruments",
    "low_subuniverse": "coverage is too sparse in the tested sub-universe",
    "runtime_timeout": "simulation runtime exceeded platform limits",
    "submit_failed": "submission request failed or exhausted retries",
    "api_rate_limit": "platform rate limit was hit",
    "concurrent_simulation_limit": "platform concurrent simulation limit was hit",
    "invalid_expression": "expression failed platform validation",
    "unknown_operator": "expression contains an unavailable or unknown operator",
    "placeholder_unreplaced": "expression still contains unresolved placeholders",
    "malformed_expression": "expression syntax or operator arity is malformed",
    "event_field_rejected": "event-input field compatibility check rejected the expression",
    "unknown": "unrecognized feedback text",
}

PATTERN_RULES: Sequence[tuple[str, Sequence[str]]] = (
    ("concurrent_simulation_limit", ("concurrent_simulation_limit_exceeded", "concurrent simulation limit")),
    ("api_rate_limit", ("429", "rate limit", "too many requests")),
    ("runtime_timeout", ("simulation_runtime_timeout", "runtime timeout", "simulation timeout", "timed out")),
    ("submit_failed", ("failed to submit", "submit failed", "max retries exceeded")),
    ("high_self_correlation", ("high_self_correlation", "self correlation", "self-correlation")),
    (
        "high_production_correlation",
        ("high_prod_correlation", "high_production_correlation", "production correlation", "prod correlation"),
    ),
    ("low_subuniverse", ("sub_universe", "subuniverse", "low sub universe", "low_subuniverse")),
    ("weight_concentration", ("weight_concentration", "weight concentration", "concentrated weight", "concentrated_weight")),
    ("unknown_operator", ("unknown operator", "inaccessible operator", "unavailable operator")),
    ("placeholder_unreplaced", ("unreplaced placeholder", "operator_placeholder", "data_field", "placeholder")),
    ("malformed_expression", ("malformed unary", "malformed binary", "invalid number of inputs", "parse error")),
    ("event_field_rejected", ("event input field", "event-input field", "does not support event inputs", "event field")),
    ("invalid_expression", ("invalid expression", "invalid alpha", "expression invalid", "syntax error")),
    ("low_fitness", ("low_fitness", "low fitness", "fitness too low")),
    ("low_sharpe", ("low_sharpe", "low sharpe", "sharpe too low")),
    ("low_turnover", ("low_turnover", "low turnover", "turnover too low")),
    ("high_turnover", ("high_turnover", "high turnover", "turnover")),
)


def classify_message(message: Any) -> str:
    text = _normalize_text(message)
    if not text:
        return "unknown"
    for label, needles in PATTERN_RULES:
        if any(needle in text for needle in needles):
            return label
    return "unknown"


def feedback_for_message(
    message: Any,
    *,
    source_row: Optional[Dict[str, Any]] = None,
    created_at: Optional[str] = None,
) -> Dict[str, Any]:
    row = source_row or {}
    label = classify_message(message)
    severity = "warning" if _check_result_from_message(message) == "WARNING" else SEVERITY_BY_LABEL[label]
    return {
        "source_row_id": row.get("id", row.get("source_row_id")),
        "alpha_id": _to_str(row.get("alpha_id")),
        "expression": _first_present(row, ("expression", "alpha_expression", "template")),
        "template": _to_str(row.get("template")),
        "success": _to_bool_or_none(row.get("success")),
        "sharpe": _to_float(row.get("sharpe")),
        "failure_label": label,
        "severity": severity,
        "raw_message": str(message or ""),
        "suspected_cause": SUSPECTED_CAUSE[label],
        "recommended_fix": RECOMMENDED_FIX[label],
        "created_at": created_at or _to_str(row.get("created_at") or row.get("timestamp")) or _utc_now(),
    }


def feedback_records_from_row(row: Dict[str, Any], *, include_success: bool = False) -> List[Dict[str, Any]]:
    success = _to_bool_or_none(row.get("success"))
    messages = extract_feedback_messages(row)
    if not include_success and success is True and not messages:
        return []

    if not messages:
        inferred = _metric_messages(row, include_success=include_success)
        messages.extend(inferred)

    if not messages and include_success:
        messages.append("success")

    records = [feedback_for_message(message, source_row=row) for message in messages]
    if not include_success:
        records = [record for record in records if record["failure_label"] != "unknown" or success is not True]
    return deduplicate_feedback_records(records)


def extract_feedback_messages(row: Dict[str, Any]) -> List[str]:
    messages: List[str] = []
    failure_context = _has_failure_context(row)
    for key in ("error_message", "status", "message"):
        _collect_message_source(row.get(key), messages, emit_missing_result=failure_context)
    _collect_check_source(row.get("checks"), messages, emit_missing_result=failure_context)

    raw = _safe_json_parse(row.get("raw_data"))
    if isinstance(raw, dict):
        for key in ("error", "error_message", "message", "status", "checks", "submission_checks", "failure", "failures"):
            if key in {"checks", "submission_checks", "failure", "failures"}:
                _collect_check_source(raw.get(key), messages, emit_missing_result=failure_context)
            else:
                _collect_message_source(raw.get(key), messages, emit_missing_result=failure_context)
        for section in ("is", "os", "metrics", "result"):
            nested = raw.get(section)
            if isinstance(nested, dict):
                for key in ("error", "error_message", "message", "checks", "submission_checks"):
                    if key in {"checks", "submission_checks"}:
                        _collect_check_source(nested.get(key), messages, emit_missing_result=failure_context)
                    else:
                        _collect_message_source(nested.get(key), messages, emit_missing_result=failure_context)
    elif isinstance(raw, list):
        _collect_check_source(raw, messages, emit_missing_result=failure_context)
    return _dedupe_strings(messages)


def deduplicate_feedback_records(records: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    deduped = []
    seen = set()
    for record in records:
        key = (
            record.get("source_row_id"),
            record.get("alpha_id"),
            record.get("failure_label"),
            _message_hash(record.get("raw_message")),
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(record)
    return deduped


def safe_json_loads(value: Any) -> Dict[str, Any]:
    parsed = _safe_json_parse(value)
    return parsed if isinstance(parsed, dict) else {}


def _safe_json_parse(value: Any) -> Any:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return None


def _metric_messages(row: Dict[str, Any], *, include_success: bool) -> List[str]:
    messages: List[str] = []
    success = _to_bool_or_none(row.get("success"))
    if success is True and not include_success:
        return messages
    sharpe = _to_float(row.get("sharpe"))
    fitness = _to_float(row.get("fitness"))
    turnover = _to_float(row.get("turnover"))
    if sharpe is not None and sharpe < 0:
        messages.append("LOW_SHARPE metric")
    if fitness is not None and fitness < 0:
        messages.append("LOW_FITNESS metric")
    if turnover is not None and turnover > 0.7:
        messages.append("HIGH_TURNOVER metric")
    if turnover is not None and turnover > 0 and turnover < 0.01:
        messages.append("LOW_TURNOVER metric")
    return messages


def _collect_message_source(value: Any, messages: List[str], *, emit_missing_result: bool) -> None:
    parsed = _safe_json_parse(value) if isinstance(value, str) else None
    if parsed is not None and _contains_check_object(parsed):
        _collect_check_source(parsed, messages, emit_missing_result=emit_missing_result)
        return
    _collect_text_value(parsed if parsed is not None else value, messages)


def _collect_text_value(value: Any, messages: List[str]) -> None:
    if value in (None, ""):
        return
    if isinstance(value, str):
        stripped = value.strip()
        parsed = _safe_json_parse(stripped)
        if parsed is not None:
            _collect_text_value(parsed, messages)
            return
        if stripped:
            messages.append(stripped)
        return
    if isinstance(value, dict):
        for item in value.values():
            _collect_text_value(item, messages)
        return
    if isinstance(value, list):
        for item in value:
            _collect_text_value(item, messages)
        return
    messages.append(str(value))


def _collect_check_source(value: Any, messages: List[str], *, emit_missing_result: bool) -> None:
    if value in (None, ""):
        return
    if isinstance(value, str):
        parsed = _safe_json_parse(value.strip())
        if parsed is not None:
            _collect_check_source(parsed, messages, emit_missing_result=emit_missing_result)
            return
        messages.append(value.strip())
        return
    if isinstance(value, list):
        for item in value:
            _collect_check_source(item, messages, emit_missing_result=emit_missing_result)
        return
    if isinstance(value, dict):
        if _looks_like_check(value):
            message = _message_from_check(value, emit_missing_result=emit_missing_result)
            if message:
                messages.append(message)
            return
        for item in value.values():
            _collect_check_source(item, messages, emit_missing_result=emit_missing_result)
        return
    messages.append(str(value))


def _looks_like_check(value: Dict[str, Any]) -> bool:
    return any(key in value for key in ("name", "check", "check_name"))


def _contains_check_object(value: Any) -> bool:
    if isinstance(value, dict):
        if _looks_like_check(value) and any(key in value for key in ("result", "status", "outcome")):
            return True
        return any(_contains_check_object(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_check_object(item) for item in value)
    return False


def _message_from_check(check: Dict[str, Any], *, emit_missing_result: bool) -> Optional[str]:
    name = _first_check_value(check, ("name", "check", "check_name", "label", "message"))
    result = _first_check_value(check, ("result", "status", "outcome"))
    result_text = str(result).strip().upper() if result not in (None, "") else ""

    if result_text in IGNORE_CHECK_RESULTS:
        return None
    if result_text and result_text not in EMIT_CHECK_RESULTS:
        return None
    if not result_text and not emit_missing_result:
        return None

    detail = _first_check_value(check, ("message", "reason", "description", "error"))
    parts = []
    if name:
        parts.append(str(name).strip())
    if result_text:
        parts.append(f"result={result_text}")
    if detail and str(detail).strip() != str(name or "").strip():
        parts.append(str(detail).strip())
    return " ".join(parts) if parts else None


def _first_check_value(check: Dict[str, Any], names: Iterable[str]) -> Optional[Any]:
    for name in names:
        value = check.get(name)
        if value not in (None, ""):
            return value
    return None


def _check_result_from_message(message: Any) -> Optional[str]:
    match = re.search(r"\bresult\s*=\s*(FAIL|ERROR|WARNING)\b", str(message or ""), flags=re.IGNORECASE)
    return match.group(1).upper() if match else None


def _has_failure_context(row: Dict[str, Any]) -> bool:
    return bool(_to_str(row.get("error_message"))) or _to_bool_or_none(row.get("success")) is False


def _normalize_text(message: Any) -> str:
    return re.sub(r"\s+", " ", str(message or "").replace("-", "_").lower()).strip()


def _dedupe_strings(values: Iterable[str]) -> List[str]:
    result = []
    seen = set()
    for value in values:
        text = str(value).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        result.append(text)
    return result


def _message_hash(message: Any) -> str:
    return hashlib.sha256(str(message or "").encode("utf-8")).hexdigest()[:12]


def _first_present(row: Dict[str, Any], names: Iterable[str]) -> Optional[str]:
    for name in names:
        value = row.get(name)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _to_float(value: Any) -> Optional[float]:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_bool_or_none(value: Any) -> Optional[bool]:
    if value in (None, ""):
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "success", "successful", "completed", "done"}:
        return True
    if text in {"0", "false", "failed", "fail", "error"}:
        return False
    return None


def _to_str(value: Any) -> Optional[str]:
    if value in (None, ""):
        return None
    return str(value)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
