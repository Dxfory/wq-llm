"""Normalize local/headless simulation result rows into stable memory records.

P1A is intentionally offline-only: no WorldQuant API calls, no credentials,
no GUI imports, no database writes, and no Submit Alpha automation.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping

try:
    from .alpha_hashing import (
        canonical_settings,
        candidate_hash as build_candidate_hash,
        expression_hash as build_expression_hash,
        family_hash as build_family_hash,
        normalize_expression,
        settings_hash as build_settings_hash,
    )
except ImportError:  # pragma: no cover - used when loaded by file-path CLI.
    from alpha_hashing import (
        canonical_settings,
        candidate_hash as build_candidate_hash,
        expression_hash as build_expression_hash,
        family_hash as build_family_hash,
        normalize_expression,
        settings_hash as build_settings_hash,
    )


SCHEMA_VERSION = "2.0"

NORMALIZED_STATUSES = {
    "success",
    "dry_run",
    "timeout",
    "rate_limited",
    "fastexpr_error",
    "syntax_error",
    "is_period_mismatch",
    "metric_fail",
    "critical_check_fail",
    "warning_only",
    "pending_correlation",
    "platform_error",
    "api_error",
    "duplicate",
    "unknown",
}

LIFECYCLE_NON_PUNISHABLE = {"timeout", "rate_limited", "platform_error", "api_error", "dry_run", "duplicate", "unknown"}
PUNISHABLE_TEMPLATE_FAILURES = {"fastexpr_error", "syntax_error", "metric_fail", "critical_check_fail"}


@dataclass(frozen=True)
class NormalizerDefaults:
    imported_at: str | None = None
    run_id: str | None = None
    batch_id: str | None = None
    chunk_id: str | None = None
    min_sharpe: float = 0.7
    min_fitness: float = 0.3


def normalize_result_row(
    raw_row: Mapping[str, Any],
    source_file: str = "",
    defaults: NormalizerDefaults | None = None,
) -> dict[str, Any]:
    if not isinstance(raw_row, Mapping):
        raise TypeError("raw_row must be a mapping")

    defaults = defaults or NormalizerDefaults()
    imported_at = defaults.imported_at or utc_now()
    run_id = str(raw_row.get("run_id") or defaults.run_id or _derive_run_id(imported_at, source_file))
    batch_id = str(raw_row.get("batch_id") or defaults.batch_id or f"batch_{run_id}_0001")
    chunk_id = raw_row.get("chunk_id") or defaults.chunk_id
    queue_id = raw_row.get("queue_id") or raw_row.get("safe_queue_id")

    raw_summary = _mapping_value(raw_row.get("raw_result_summary"))
    expression = _first_text(
        raw_row.get("expression"),
        raw_row.get("alpha_expression"),
        raw_row.get("formula"),
        raw_summary.get("expression"),
    )
    normalized_expression = _first_text(raw_row.get("normalized_expression"), normalize_expression(expression))
    expr_hash = _first_text(raw_row.get("expression_hash"), build_expression_hash(normalized_expression))

    settings = _extract_settings(raw_row, raw_summary)
    settings_h = _first_text(raw_row.get("settings_hash"), build_settings_hash(settings))
    cand_hash = _first_text(raw_row.get("candidate_hash"), build_candidate_hash(expr_hash, settings_h))
    fam_hash = _first_text(
        raw_row.get("family_hash"),
        build_family_hash(
            normalized_expression,
            settings,
            field_family=raw_row.get("field_family"),
            operator_family=raw_row.get("operator_family"),
            lookback_buckets=raw_row.get("lookback_buckets"),
        ),
    )

    alpha_id = _first_identifier_text(raw_row.get("alpha_id"), raw_row.get("source_alpha_id"), raw_row.get("submitted_alpha")) or None
    candidate_id = _first_text(
        raw_row.get("candidate_id"),
        raw_row.get("source_candidate_id"),
        queue_id,
        f"cand_import_{cand_hash.removeprefix('candh_')[:12]}",
    )
    template_id = _first_text(raw_row.get("template_id"), "tpl_unknown")
    simulation_status = _first_text(raw_row.get("simulation_status"), raw_row.get("status"), raw_row.get("result_status"), "unknown")
    error_message = _first_text(
        raw_row.get("error_message"),
        raw_row.get("error"),
        raw_summary.get("error_message"),
        raw_summary.get("error"),
        raw_summary.get("warning"),
    )
    error_type = _first_text(raw_row.get("error_type"), raw_row.get("error_classification"), raw_summary.get("error_classification")) or None

    checks = normalize_checks(raw_row)
    metrics = extract_metrics(raw_row)
    last_http_status = _to_int(raw_row.get("last_http_status") or raw_summary.get("last_http_status"))
    text = _classification_text(
        simulation_status,
        error_type,
        error_message,
        raw_row.get("last_response_text"),
        raw_summary.get("last_response_text"),
        raw_summary.get("message"),
        raw_summary.get("status"),
    )

    normalized_status = classify_result(
        raw_row=raw_row,
        raw_text=text,
        simulation_status=simulation_status,
        alpha_id=alpha_id,
        checks=checks,
        metrics=metrics,
        last_http_status=last_http_status,
        min_sharpe=defaults.min_sharpe,
        min_fitness=defaults.min_fitness,
    )

    if normalized_status in {"timeout", "rate_limited", "platform_error", "api_error", "dry_run"}:
        metrics = {key: None for key in metrics}

    warnings = _collect_warnings(raw_row, raw_summary, checks)
    normalization_warnings = _normalization_warnings(normalized_expression, settings, metrics, normalized_status)

    result_id = _first_text(raw_row.get("result_id"), _derive_result_id(cand_hash, alpha_id, queue_id, raw_row.get("simulation_url"), normalized_status))
    created_at = _first_text(raw_row.get("created_at"), raw_row.get("queued_at"), raw_row.get("submitted_at"), imported_at)

    return {
        "schema_version": SCHEMA_VERSION,
        "result_id": result_id,
        "run_id": run_id,
        "batch_id": batch_id,
        "chunk_id": chunk_id,
        "queue_id": queue_id,
        "candidate_id": candidate_id,
        "template_id": template_id,
        "alpha_id": alpha_id,
        "expression": expression,
        "normalized_expression": normalized_expression,
        "expression_hash": expr_hash,
        "settings_hash": settings_h,
        "candidate_hash": cand_hash,
        "family_hash": fam_hash,
        "region": settings["region"],
        "universe": settings["universe"],
        "delay": settings["delay"],
        "neutralization": settings["neutralization"],
        "decay": settings["decay"],
        "truncation": settings["truncation"],
        "pasteurization": settings["pasteurization"],
        "nanHandling": settings["nanHandling"],
        "unitHandling": settings["unitHandling"],
        "language": settings["language"],
        "instrumentType": settings["instrumentType"],
        "simulation_status": simulation_status,
        "normalized_status": normalized_status,
        "error_type": error_type or (normalized_status if normalized_status not in {"success", "warning_only", "pending_correlation"} else None),
        "error_message": error_message or None,
        "is_punishable_template_failure": normalized_status in PUNISHABLE_TEMPLATE_FAILURES,
        "sharpe": metrics["sharpe"],
        "fitness": metrics["fitness"],
        "returns": metrics["returns"],
        "turnover": metrics["turnover"],
        "drawdown": metrics["drawdown"],
        "margin": metrics["margin"],
        "long_count": metrics["long_count"],
        "short_count": metrics["short_count"],
        "checks": checks,
        "warnings": warnings,
        "quality_score": None,
        "simulation_url": _first_text(raw_row.get("simulation_url"), raw_row.get("progress_url"), raw_summary.get("progress_url")) or None,
        "last_http_status": last_http_status,
        "last_response_text_short": _short_text(raw_row.get("last_response_text") or raw_summary.get("last_response_text")),
        "source_file": source_file or None,
        "raw_payload": dict(raw_row),
        "raw_payload_path": None,
        "normalization_warnings": normalization_warnings,
        "created_at": created_at,
        "updated_at": imported_at,
        "imported_at": imported_at,
    }


def classify_result(
    *,
    raw_row: Mapping[str, Any],
    raw_text: str,
    simulation_status: str,
    alpha_id: str | None,
    checks: Mapping[str, list[Any]],
    metrics: Mapping[str, float | int | None],
    last_http_status: int | None,
    min_sharpe: float = 0.7,
    min_fitness: float = 0.3,
) -> str:
    lower_status = simulation_status.lower()
    if _contains_any(raw_text, ["dry_run", "dry-run", "dry run"]) or lower_status == "dry_run_planned":
        return "dry_run"
    if _contains_any(raw_text, ["duplicate", "already imported", "same candidate_hash"]):
        return "duplicate"
    if last_http_status == 429 or _contains_any(raw_text, ["rate limit", "rate_limited", "too many requests", "concurrent_simulation_limit_exceeded", "concurrent simulation limit"]):
        return "rate_limited"
    if _contains_any(raw_text, ["simulation_runtime_timeout", "simulation_stale_timeout", "timed out", "timeout", "stale progress"]):
        return "timeout"
    if (last_http_status is not None and 500 <= last_http_status <= 599) or _contains_any(raw_text, ["platform unavailable", "maintenance", "service unavailable", "bad gateway", "gateway timeout"]):
        return "platform_error"
    if last_http_status in {401, 403, 404} or _contains_any(raw_text, ["unauthorized", "forbidden", "request exception", "missing progress url", "authentication failed"]):
        return "api_error"
    if _contains_any(raw_text, ["fastexpr", "compile error", "compiler error", "unknown operator", "invalid operator", "invalid number of inputs", "invalid input"]):
        return "fastexpr_error"
    expression = str(raw_row.get("expression") or "")
    if _contains_any(raw_text, ["syntax error", "parse error", "malformed expression", "unreplaced placeholder"]) or re.search(r"\b(operator|data_field)\d*\b", expression, re.IGNORECASE):
        return "syntax_error"
    if _contains_any(raw_text, ["is period mismatch", "in-sample period mismatch", "is_period_mismatch", "period mismatch"]):
        return "is_period_mismatch"
    if checks.get("fail") or checks.get("error"):
        return "critical_check_fail"
    if _completed_status(simulation_status) and not alpha_id:
        return "api_error"
    if _metric_failed(metrics, min_sharpe=min_sharpe, min_fitness=min_fitness):
        return "metric_fail"
    pending_text = " ".join(str(item).lower() for item in checks.get("pending", []))
    if "correlation" in pending_text:
        return "pending_correlation"
    if checks.get("warning"):
        return "warning_only"
    if alpha_id and _completed_status(simulation_status):
        return "success"
    return "unknown"


def normalize_checks(raw_row: Mapping[str, Any]) -> dict[str, list[Any]]:
    checks = {"pass": [], "fail": [], "warning": [], "pending": [], "error": [], "raw": []}

    for key, bucket in [
        ("pass_checks", "pass"),
        ("fail_checks", "fail"),
        ("warning_checks", "warning"),
        ("pending_checks", "pending"),
        ("error_checks", "error"),
    ]:
        for item in _list_value(raw_row.get(key)):
            checks[bucket].append(_check_name(item))

    for item in _iter_raw_checks(raw_row):
        if isinstance(item, Mapping):
            checks["raw"].append(dict(item))
            name = _check_name(item)
            status = _first_text(item.get("result"), item.get("status"), item.get("outcome")).upper()
        else:
            name = _check_name(item)
            status = ""
        if status == "PASS":
            checks["pass"].append(name)
        elif status == "FAIL":
            checks["fail"].append(name)
        elif status == "ERROR":
            checks["error"].append(name)
        elif status == "WARNING":
            checks["warning"].append(name)
        elif status == "PENDING":
            checks["pending"].append(name)

    for key in ("pass", "fail", "warning", "pending", "error"):
        checks[key] = _unique([str(item) for item in checks[key] if str(item).strip()])
    return checks


def extract_metrics(raw_row: Mapping[str, Any]) -> dict[str, float | int | None]:
    raw_summary = _mapping_value(raw_row.get("raw_result_summary"))
    nested_metrics = _mapping_value(raw_row.get("metrics")) or _mapping_value(raw_summary.get("metrics"))
    metrics = {}
    for key in ("sharpe", "fitness", "returns", "turnover", "drawdown", "margin", "long_count", "short_count"):
        metrics[key] = _to_number(raw_row.get(key), nested_metrics.get(key), raw_summary.get(key))
    if metrics["long_count"] is not None:
        metrics["long_count"] = int(metrics["long_count"])
    if metrics["short_count"] is not None:
        metrics["short_count"] = int(metrics["short_count"])
    return metrics


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _extract_settings(raw_row: Mapping[str, Any], raw_summary: Mapping[str, Any]) -> dict[str, Any]:
    settings = {}
    for source in (_mapping_value(raw_summary.get("settings")), _mapping_value(raw_row.get("settings")), raw_row):
        for key in ("region", "universe", "delay", "neutralization", "decay", "truncation", "pasteurization", "nanHandling", "unitHandling", "language", "instrumentType", "instrument_type"):
            if key in source and source[key] not in (None, ""):
                settings[key] = source[key]
    return canonical_settings(settings)


def _classification_text(*parts: Any) -> str:
    text_parts = []
    for part in parts:
        if part is None:
            continue
        if isinstance(part, str):
            text_parts.append(part)
        else:
            try:
                text_parts.append(json.dumps(part, sort_keys=True, default=str))
            except TypeError:
                text_parts.append(str(part))
    return " ".join(text_parts).lower()


def _collect_warnings(raw_row: Mapping[str, Any], raw_summary: Mapping[str, Any], checks: Mapping[str, list[Any]]) -> list[str]:
    warnings: list[str] = []
    for value in (raw_row.get("warnings"), raw_row.get("warning"), raw_summary.get("warning")):
        warnings.extend(str(item) for item in _list_value(value) if str(item).strip())
    warnings.extend(str(item) for item in checks.get("warning", []))
    return _unique(warnings)


def _normalization_warnings(normalized_expression: str, settings: Mapping[str, Any], metrics: Mapping[str, Any], normalized_status: str) -> list[str]:
    warnings = []
    if not normalized_expression:
        warnings.append("missing_expression")
    if normalized_status not in {"dry_run", "timeout", "rate_limited", "platform_error", "api_error"}:
        if metrics.get("sharpe") is None:
            warnings.append("missing_sharpe")
        if metrics.get("fitness") is None:
            warnings.append("missing_fitness")
    for key in ("region", "universe", "delay", "neutralization"):
        if settings.get(key) in (None, ""):
            warnings.append(f"missing_setting_{key}")
    return warnings


def _metric_failed(metrics: Mapping[str, Any], *, min_sharpe: float, min_fitness: float) -> bool:
    sharpe = metrics.get("sharpe")
    fitness = metrics.get("fitness")
    if sharpe is not None and float(sharpe) < min_sharpe:
        return True
    if fitness is not None and float(fitness) < min_fitness:
        return True
    return False


def _completed_status(status: str) -> bool:
    text = str(status).lower()
    return text in {"completed", "success", "passed"} or "completed" in text


def _derive_run_id(imported_at: str, source_file: str) -> str:
    stamp = imported_at.replace("-", "").replace(":", "").replace("T", "_")[:15]
    suffix = hashlib.sha256(f"{imported_at}|{source_file}".encode("utf-8")).hexdigest()[:8]
    return f"run_{stamp}_{suffix}"


def _derive_result_id(candidate_hash: str, alpha_id: str | None, queue_id: Any, simulation_url: Any, status: str) -> str:
    payload = "|".join(str(value or "") for value in (candidate_hash, alpha_id, queue_id, simulation_url, status))
    return "res_" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def _mapping_value(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _list_value(value: Any) -> list[Any]:
    if value is None or value == "":
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def _iter_raw_checks(raw_row: Mapping[str, Any]) -> list[Any]:
    raw_summary = _mapping_value(raw_row.get("raw_result_summary"))
    items: list[Any] = []
    for source in (raw_row, raw_summary):
        for key in ("checks", "checkResults", "is_checks"):
            value = source.get(key)
            if isinstance(value, list):
                items.extend(value)
    return items


def _check_name(item: Any) -> str:
    if isinstance(item, Mapping):
        return _first_text(item.get("name"), item.get("check"), item.get("title"), item.get("id"), "unknown_check")
    return str(item)


def _first_text(*values: Any) -> str:
    for value in values:
        if value is None:
            continue
        text = str(value).strip()
        if text:
            return text
    return ""


def _first_identifier_text(*values: Any) -> str:
    for value in values:
        if value is None or isinstance(value, bool):
            continue
        text = str(value).strip()
        if not text or text.lower() in {"false", "true", "none", "null"}:
            continue
        return text
    return ""


def _to_number(*values: Any) -> float | int | None:
    for value in values:
        if value in (None, ""):
            continue
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            return value
        text = str(value).strip()
        if not text:
            continue
        try:
            return float(text.rstrip("%"))
        except ValueError:
            continue
    return None


def _to_int(value: Any) -> int | None:
    number = _to_number(value)
    return int(number) if number is not None else None


def _short_text(value: Any, limit: int = 500) -> str | None:
    if value in (None, ""):
        return None
    text = str(value)
    return text[:limit]


def _contains_any(text: str, needles: list[str]) -> bool:
    return any(needle in text for needle in needles)


def _unique(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result
