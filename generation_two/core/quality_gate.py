"""Offline quality gate for normalized headless simulation results.

P1C is a standalone sidecar layer. It does not call WorldQuant APIs, does not
touch credentials, does not write databases, and does not automate Submit Alpha.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


SCHEMA_VERSION = "2.0"

SUBMIT_REVIEW_STATUSES = {"success", "warning_only", "pending_correlation"}
RETRY_OR_IGNORE_STATUSES = {
    "timeout",
    "rate_limited",
    "platform_error",
    "api_error",
    "submitted_pending_monitor",
    "submitted_pending_poll",
    "still_running_with_progress_url",
    "pending_or_running_with_progress_url",
    "poll_later_pending",
    "poll_later_running",
    "poll_later_failed",
    "poll_later_error",
    "poll_once_failed",
    "poll_once_pending",
    "poll_once_running",
    "poll_once_incomplete",
    "poll_once_api_error",
    "poll_api_error",
    "completed_missing_metrics",
    "simulation_completed_missing_metrics",
    "alpha_details_missing",
    "lifecycle_error",
    "runtime_timeout_with_progress_url",
    "submit_only_checkpointed",
    "blocked_by_retry_policy",
    "existing_success_skipped",
    "existing_success_skipped_with_metrics",
    "failed_without_retry_permission",
    "not_attempted_policy_blocked",
    "skipped_retry_failed_without_permission",
    "interrupted_with_progress_url",
    "interrupted_before_progress_url",
    "submit_timeout_without_progress_url",
    "submit_failed_without_progress_url",
    "user_interrupt_after_submit",
    "user_interrupt_before_submit_confirmed",
    "api_submit_timeout",
    "api_submit_hard_timeout",
    "api_submit_error",
}
TEMPLATE_FAILURE_STATUSES = {"syntax_error", "fastexpr_error", "metric_fail", "critical_check_fail"}
QUALITY_REJECT_STATUSES = {
    "critical_check_fail",
    "is_period_mismatch",
    "syntax_error",
    "fastexpr_error",
    "metric_fail",
}


@dataclass(frozen=True)
class QualityGateConfig:
    min_sharpe: float = 1.25
    min_fitness: float = 1.0
    min_turnover: float = 0.01
    max_turnover: float = 0.70
    max_drawdown: float | None = None
    min_margin: float | None = None
    warning_penalty: float = 0.05
    pending_correlation_penalty: float = 0.15
    quality_score_min_for_review: float = 0.60
    weights: dict[str, float] = field(
        default_factory=lambda: {
            "sharpe": 0.25,
            "fitness": 0.20,
            "returns": 0.12,
            "turnover": 0.12,
            "drawdown": 0.10,
            "margin": 0.08,
            "freshness": 0.05,
            "family_diversity": 0.05,
            "confidence": 0.03,
        }
    )

    def with_overrides(self, **overrides: Any) -> "QualityGateConfig":
        values = {
            "min_sharpe": self.min_sharpe,
            "min_fitness": self.min_fitness,
            "min_turnover": self.min_turnover,
            "max_turnover": self.max_turnover,
            "max_drawdown": self.max_drawdown,
            "min_margin": self.min_margin,
            "warning_penalty": self.warning_penalty,
            "pending_correlation_penalty": self.pending_correlation_penalty,
            "quality_score_min_for_review": self.quality_score_min_for_review,
            "weights": dict(self.weights),
        }
        for key, value in overrides.items():
            if value is not None and key in values:
                values[key] = value
        return QualityGateConfig(**values)


@dataclass(frozen=True)
class QualityGateDecision:
    gate_decision: str
    gate_reason: str
    hard_gate_passed: bool
    is_template_failure: bool
    is_retryable_lifecycle_failure: bool


def load_quality_gate_config(path: str | Path | None = None) -> QualityGateConfig:
    if not path:
        return QualityGateConfig()
    config_path = Path(path)
    if not config_path.exists():
        return QualityGateConfig()
    data = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return QualityGateConfig()
    allowed = {
        "min_sharpe",
        "min_fitness",
        "min_turnover",
        "max_turnover",
        "max_drawdown",
        "min_margin",
        "warning_penalty",
        "pending_correlation_penalty",
        "quality_score_min_for_review",
        "weights",
    }
    return QualityGateConfig(**{key: value for key, value in data.items() if key in allowed})


def classify_hard_gate(record: Mapping[str, Any], config: QualityGateConfig | None = None) -> QualityGateDecision:
    config = config or QualityGateConfig()
    status = str(record.get("normalized_status") or "").strip().lower()
    failed_checks = _failed_checks(record)
    diagnostic_text = _diagnostic_text(record)

    if status == "duplicate":
        return QualityGateDecision("duplicate_ignore", "duplicate", False, False, False)
    if status == "skipped_limit":
        return QualityGateDecision("insufficient_data", "skipped_limit", False, False, False)
    if status in {"not_submitted_due_to_limit", "poll_only_no_progress_url", "not_selected_due_to_max_batch_size"}:
        return QualityGateDecision("insufficient_data", status, False, False, False)
    if status in RETRY_OR_IGNORE_STATUSES:
        return QualityGateDecision("retry_or_ignore", status, False, False, True)
    if status == "dry_run":
        return QualityGateDecision("insufficient_data", "dry_run", False, False, False)
    if status == "is_period_mismatch":
        return QualityGateDecision("quality_reject", "is_period_mismatch", False, False, False)
    if status in {"syntax_error", "fastexpr_error"}:
        return QualityGateDecision("quality_reject", status, False, True, False)
    if status in {"metric_fail", "critical_check_fail"}:
        return QualityGateDecision("quality_reject", status, False, True, False)
    if failed_checks:
        return QualityGateDecision("quality_reject", "critical_check_fail", False, True, False)
    if status == "unknown":
        inferred = _classify_unknown_status(record, diagnostic_text, config)
        if inferred is not None:
            return inferred
    if status not in SUBMIT_REVIEW_STATUSES:
        return QualityGateDecision("unknown_review", f"unsupported_status:{status or 'missing'}", False, False, False)

    return _classify_success_like_metrics(record, config, "passed_hard_gate")


def _classify_success_like_metrics(
    record: Mapping[str, Any], config: QualityGateConfig, passed_reason: str
) -> QualityGateDecision:
    if not _text(record.get("alpha_id")):
        return QualityGateDecision("quality_reject", "missing_alpha_id", False, False, False)

    sharpe = _number(record.get("sharpe"))
    fitness = _number(record.get("fitness"))
    if sharpe is None or fitness is None:
        status = str(record.get("normalized_status") or record.get("simulation_status") or "").strip().lower()
        if status in {"completed_missing_metrics", "simulation_completed_missing_metrics", "alpha_details_missing"}:
            return QualityGateDecision("retry_or_ignore", "alpha_details_missing", False, False, True)
        return QualityGateDecision("insufficient_data", "missing_required_metric", False, False, False)
    if sharpe < config.min_sharpe:
        return QualityGateDecision("quality_reject", "low_sharpe", False, True, False)
    if fitness < config.min_fitness:
        return QualityGateDecision("quality_reject", "low_fitness", False, True, False)

    turnover = _number(record.get("turnover"))
    if turnover is not None:
        if turnover < config.min_turnover:
            return QualityGateDecision("quality_reject", "turnover_below_min", False, True, False)
        if turnover > config.max_turnover:
            return QualityGateDecision("quality_reject", "turnover_above_max", False, True, False)

    drawdown = _number(record.get("drawdown"))
    if config.max_drawdown is not None and drawdown is not None and drawdown > config.max_drawdown:
        return QualityGateDecision("quality_reject", "drawdown_above_max", False, True, False)

    margin = _number(record.get("margin"))
    if config.min_margin is not None and margin is not None and margin < config.min_margin:
        return QualityGateDecision("quality_reject", "margin_below_min", False, True, False)

    return QualityGateDecision("submit_review", passed_reason, True, False, False)


def _classify_unknown_status(
    record: Mapping[str, Any], diagnostic_text: str, config: QualityGateConfig
) -> QualityGateDecision | None:
    if _contains_any(diagnostic_text, ["timeout", "timed out", "stale progress"]):
        return QualityGateDecision("retry_or_ignore", "timeout_like_unknown", False, False, True)
    if _contains_any(diagnostic_text, ["429", "rate limit", "rate_limited", "too many requests", "concurrent_simulation_limit"]):
        return QualityGateDecision("retry_or_ignore", "rate_limited_like_unknown", False, False, True)
    if _contains_any(diagnostic_text, ["platform", "service unavailable", "maintenance", "bad gateway", "gateway timeout"]):
        return QualityGateDecision("retry_or_ignore", "platform_error_like_unknown", False, False, True)
    if _contains_any(diagnostic_text, ["api_error", "request exception", "authentication failed", "missing progress url"]):
        return QualityGateDecision("retry_or_ignore", "api_error_like_unknown", False, False, True)
    if _contains_any(diagnostic_text, ["fastexpr", "compile error", "compiler error", "unknown operator", "invalid operator"]):
        return QualityGateDecision("quality_reject", "fastexpr_error_like_unknown", False, True, False)
    if _contains_any(diagnostic_text, ["syntax error", "parse error", "malformed expression", "unreplaced placeholder"]):
        return QualityGateDecision("quality_reject", "syntax_error_like_unknown", False, True, False)

    sharpe = _number(record.get("sharpe"))
    fitness = _number(record.get("fitness"))
    alpha_id = _text(record.get("alpha_id"))
    if alpha_id:
        return _classify_success_like_metrics(record, config, "passed_hard_gate_unknown_status")
    if not alpha_id and sharpe is None and fitness is None:
        if _contains_any(diagnostic_text, ["skipped", "not_selected", "not selected", "stopped_on_error_count", "max_batch_size"]):
            return QualityGateDecision("insufficient_data", "not_simulated", False, False, False)
        return QualityGateDecision("insufficient_data", "missing_alpha_id_and_metrics", False, False, False)
    return QualityGateDecision("insufficient_data", "ambiguous_unknown_status", False, False, False)


def compute_quality_score(record: Mapping[str, Any], config: QualityGateConfig | None = None) -> tuple[float | None, dict[str, float]]:
    config = config or QualityGateConfig()
    status = str(record.get("normalized_status") or "").strip().lower()
    scoreable_unknown = status == "unknown" and bool(_text(record.get("alpha_id")))
    if status not in SUBMIT_REVIEW_STATUSES and not scoreable_unknown:
        return None, {}

    sharpe = _number(record.get("sharpe"))
    fitness = _number(record.get("fitness"))
    if sharpe is None or fitness is None:
        return None, {}

    components = {
        "sharpe": _clamp((sharpe - 0.3) / (2.0 - 0.3)),
        "fitness": _clamp((fitness - 0.1) / (1.5 - 0.1)),
        "returns": _clamp((_number(record.get("returns")) or 0.0) / 0.15),
        "turnover": _turnover_quality(_number(record.get("turnover")), config),
        "drawdown": _drawdown_quality(_number(record.get("drawdown"))),
        "margin": _clamp((_number(record.get("margin")) or 0.0) / 0.002),
        "freshness": _freshness_score(record),
        "family_diversity": 0.5,
        "confidence": 0.5,
    }
    raw_score = sum(components[key] * config.weights.get(key, 0.0) for key in components)
    warning_count = len(_warnings(record))
    penalty = warning_count * config.warning_penalty
    if status == "pending_correlation":
        penalty += config.pending_correlation_penalty
        components["pending_correlation_penalty"] = config.pending_correlation_penalty
    if warning_count:
        components["warning_penalty"] = warning_count * config.warning_penalty
    score = _clamp(raw_score - penalty)
    components["raw_score"] = round(raw_score, 6)
    components["total_penalty"] = round(penalty, 6)
    components["quality_score"] = round(score, 6)
    return round(score, 6), components


def evaluate_quality_gate(record: Mapping[str, Any], config: QualityGateConfig | None = None) -> dict[str, Any]:
    config = config or QualityGateConfig()
    decision = classify_hard_gate(record, config)
    score, components = compute_quality_score(record, config) if decision.gate_decision == "submit_review" else (None, {})

    gate_decision = decision.gate_decision
    gate_reason = decision.gate_reason
    if decision.hard_gate_passed:
        if score is None:
            gate_decision = "insufficient_data"
            gate_reason = "missing_score"
        elif score < config.quality_score_min_for_review:
            gate_decision = "quality_reject"
            gate_reason = "quality_score_below_min"

    return {
        "schema_version": SCHEMA_VERSION,
        "result_id": record.get("result_id"),
        "candidate_hash": record.get("candidate_hash"),
        "expression_hash": record.get("expression_hash"),
        "family_hash": record.get("family_hash"),
        "alpha_id": record.get("alpha_id"),
        "expression": record.get("expression"),
        "normalized_status": record.get("normalized_status"),
        "gate_decision": gate_decision,
        "gate_reason": gate_reason,
        "is_template_failure": bool(decision.is_template_failure),
        "is_retryable_lifecycle_failure": bool(decision.is_retryable_lifecycle_failure),
        "hard_gate_passed": bool(decision.hard_gate_passed),
        "quality_score": score,
        "score_components": components,
        "failed_checks": _failed_checks(record),
        "warnings": _warnings(record),
        "submit_alpha_allowed": False,
        "auto_submit_allowed": False,
        "created_at": _utc_now(),
        "original_record": dict(record),
    }


def _failed_checks(record: Mapping[str, Any]) -> list[str]:
    checks = record.get("checks")
    failed: list[str] = []
    if isinstance(checks, Mapping):
        for key in ("fail", "error"):
            value = checks.get(key)
            if isinstance(value, list):
                failed.extend(str(item) for item in value if str(item).strip())
    for key in ("fail_checks", "error_checks"):
        value = record.get(key)
        if isinstance(value, list):
            failed.extend(str(item) for item in value if str(item).strip())
    return _unique(failed)


def _warnings(record: Mapping[str, Any]) -> list[str]:
    warnings: list[str] = []
    value = record.get("warnings")
    if isinstance(value, list):
        warnings.extend(str(item) for item in value if str(item).strip())
    checks = record.get("checks")
    if isinstance(checks, Mapping):
        value = checks.get("warning")
        if isinstance(value, list):
            warnings.extend(str(item) for item in value if str(item).strip())
    return _unique(warnings)


def _diagnostic_text(record: Mapping[str, Any]) -> str:
    parts = [
        record.get("normalized_status"),
        record.get("simulation_status"),
        record.get("error_type"),
        record.get("error_message"),
        record.get("last_response_text_short"),
    ]
    original = record.get("original_record")
    if isinstance(original, Mapping):
        parts.extend(
            [
                original.get("simulation_status"),
                original.get("error_type"),
                original.get("error_message"),
                original.get("last_response_text_short"),
            ]
        )
    return " ".join(str(part).lower() for part in parts if part not in (None, ""))


def _turnover_quality(turnover: float | None, config: QualityGateConfig) -> float:
    if turnover is None:
        return 0.5
    if config.min_turnover <= turnover <= config.max_turnover:
        midpoint = (config.min_turnover + config.max_turnover) / 2
        span = max((config.max_turnover - config.min_turnover) / 2, 0.01)
        return _clamp(1 - abs(turnover - midpoint) / (span * 1.5))
    return 0.0


def _drawdown_quality(drawdown: float | None) -> float:
    if drawdown is None:
        return 0.5
    return _clamp(1 - drawdown / 0.20)


def _freshness_score(record: Mapping[str, Any]) -> float:
    timestamp = _text(record.get("imported_at") or record.get("created_at"))
    if not timestamp:
        return 0.5
    try:
        parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except ValueError:
        return 0.5
    age_days = max((datetime.now(timezone.utc) - parsed).days, 0)
    return _clamp(1 - age_days / 365)


def _number(value: Any) -> float | None:
    if value in (None, "") or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value).strip())
    except ValueError:
        return None


def _text(value: Any) -> str:
    if value is None or isinstance(value, bool):
        return ""
    return str(value).strip()


def _contains_any(text: str, needles: list[str]) -> bool:
    return any(needle in text for needle in needles)


def _clamp(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    return max(lower, min(upper, float(value)))


def _unique(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
