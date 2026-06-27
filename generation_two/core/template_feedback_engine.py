"""Sidecar template feedback attribution for P1C quality-gate decisions.

P2 is offline-only. This module does not call WorldQuant APIs, does not touch
credentials or databases, and does not integrate with Step4/Step5/Step6.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

try:
    from .alpha_hashing import extract_lookback_buckets, extract_operators, family_key, normalize_expression
except ImportError:  # pragma: no cover - supports direct script imports
    from alpha_hashing import extract_lookback_buckets, extract_operators, family_key, normalize_expression


SCHEMA_VERSION = "2.0"

POSITIVE_SIGNAL = "positive_signal"
WEAK_POSITIVE_SIGNAL = "weak_positive_signal"
TEMPLATE_NEGATIVE_SIGNAL = "template_negative_signal"
ALPHA_NEGATIVE_SIGNAL = "alpha_negative_signal"
LIFECYCLE_NEUTRAL = "lifecycle_neutral"
INSUFFICIENT_DATA_NEUTRAL = "insufficient_data_neutral"

FEEDBACK_SIGNALS = {
    POSITIVE_SIGNAL,
    WEAK_POSITIVE_SIGNAL,
    TEMPLATE_NEGATIVE_SIGNAL,
    ALPHA_NEGATIVE_SIGNAL,
    LIFECYCLE_NEUTRAL,
    INSUFFICIENT_DATA_NEUTRAL,
}

TEMPLATE_ERROR_MARKERS = (
    "fastexpr",
    "syntax",
    "operator",
    "unknown operator",
    "invalid operator",
    "parse",
    "malformed",
    "placeholder",
    "structure",
    "compile",
    "compiler",
)


@dataclass(frozen=True)
class TemplateFeedbackRecord:
    schema_version: str
    result_id: str | None
    template_id: str
    template_signature: str
    feedback_signal: str
    feedback_reason: str
    gate_decision: str
    gate_reason: str
    punish_template: bool
    alpha_id: str | None
    candidate_hash: str | None
    expression_hash: str | None
    family_hash: str | None
    expression: str | None
    source_file: str | None
    row: dict[str, Any] = field(repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "result_id": self.result_id,
            "template_id": self.template_id,
            "template_signature": self.template_signature,
            "feedback_signal": self.feedback_signal,
            "feedback_reason": self.feedback_reason,
            "gate_decision": self.gate_decision,
            "gate_reason": self.gate_reason,
            "punish_template": self.punish_template,
            "alpha_id": self.alpha_id,
            "candidate_hash": self.candidate_hash,
            "expression_hash": self.expression_hash,
            "family_hash": self.family_hash,
            "expression": self.expression,
            "source_file": self.source_file,
        }


@dataclass
class TemplateScorecard:
    schema_version: str
    template_id: str
    template_signature: str
    total_records: int = 0
    simulated_records: int = 0
    submit_review_count: int = 0
    quality_reject_count: int = 0
    retry_or_ignore_count: int = 0
    insufficient_data_count: int = 0
    positive_signal_count: int = 0
    weak_positive_signal_count: int = 0
    template_negative_signal_count: int = 0
    alpha_negative_signal_count: int = 0
    lifecycle_neutral_count: int = 0
    insufficient_data_neutral_count: int = 0
    avg_sharpe: float | None = None
    avg_fitness: float | None = None
    avg_turnover: float | None = None
    avg_returns: float | None = None
    avg_drawdown: float | None = None
    best_alpha_id: str | None = None
    best_expression: str | None = None
    best_fitness: float | None = None
    best_sharpe: float | None = None
    top_error_types: dict[str, int] = field(default_factory=dict)
    top_warning_types: dict[str, int] = field(default_factory=dict)
    source_file_distribution: dict[str, int] = field(default_factory=dict)
    last_seen_at_utc: str | None = None
    template_score: float = 50.0
    confidence_score: float = 0.0
    exploration_priority: float = 0.0
    exploitation_priority: float = 0.0
    mutation_priority: float = 0.0
    template_status: str = "insufficient_evidence"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "template_id": self.template_id,
            "template_signature": self.template_signature,
            "total_records": self.total_records,
            "simulated_records": self.simulated_records,
            "submit_review_count": self.submit_review_count,
            "quality_reject_count": self.quality_reject_count,
            "retry_or_ignore_count": self.retry_or_ignore_count,
            "insufficient_data_count": self.insufficient_data_count,
            "positive_signal_count": self.positive_signal_count,
            "weak_positive_signal_count": self.weak_positive_signal_count,
            "template_negative_signal_count": self.template_negative_signal_count,
            "alpha_negative_signal_count": self.alpha_negative_signal_count,
            "lifecycle_neutral_count": self.lifecycle_neutral_count,
            "insufficient_data_neutral_count": self.insufficient_data_neutral_count,
            "avg_sharpe": self.avg_sharpe,
            "avg_fitness": self.avg_fitness,
            "avg_turnover": self.avg_turnover,
            "avg_returns": self.avg_returns,
            "avg_drawdown": self.avg_drawdown,
            "best_alpha_id": self.best_alpha_id,
            "best_expression": self.best_expression,
            "best_fitness": self.best_fitness,
            "best_sharpe": self.best_sharpe,
            "top_error_types": dict(self.top_error_types),
            "top_warning_types": dict(self.top_warning_types),
            "source_file_distribution": dict(self.source_file_distribution),
            "last_seen_at_utc": self.last_seen_at_utc,
            "template_score": self.template_score,
            "confidence_score": self.confidence_score,
            "exploration_priority": self.exploration_priority,
            "exploitation_priority": self.exploitation_priority,
            "mutation_priority": self.mutation_priority,
            "template_status": self.template_status,
            "submit_alpha_allowed": False,
            "auto_submit_allowed": False,
        }


def classify_template_feedback(row: Mapping[str, Any]) -> TemplateFeedbackRecord:
    original = _original(row)
    gate_decision = _text(row.get("gate_decision"))
    gate_reason = _text(row.get("gate_reason"))
    is_template_failure = bool(row.get("is_template_failure"))
    error_type = _text(original.get("error_type") or row.get("error_type")).lower()
    error_message = _text(original.get("error_message") or row.get("error_message")).lower()
    normalized_status = _text(row.get("normalized_status") or original.get("normalized_status")).lower()
    template_id, template_signature = identify_template(row)

    feedback_signal = INSUFFICIENT_DATA_NEUTRAL
    feedback_reason = "default_insufficient_data"
    punish_template = False

    if gate_decision == "submit_review":
        if _number(_value(row, "quality_score")) is not None and _number(_value(row, "quality_score")) < 0.75:
            feedback_signal = WEAK_POSITIVE_SIGNAL
            feedback_reason = "submit_review_low_confidence_score"
        else:
            feedback_signal = POSITIVE_SIGNAL
            feedback_reason = "submit_review"
    elif gate_decision == "quality_reject":
        if is_template_failure or _contains_template_error(error_type, error_message, gate_reason, normalized_status):
            feedback_signal = TEMPLATE_NEGATIVE_SIGNAL
            feedback_reason = gate_reason or "template_failure"
            punish_template = True
        else:
            feedback_signal = ALPHA_NEGATIVE_SIGNAL
            feedback_reason = gate_reason or "alpha_specific_reject"
    elif gate_decision == "retry_or_ignore":
        feedback_signal = LIFECYCLE_NEUTRAL
        feedback_reason = gate_reason or "retry_or_ignore"
    elif gate_decision in {"insufficient_data", "duplicate_ignore"}:
        feedback_signal = INSUFFICIENT_DATA_NEUTRAL
        feedback_reason = gate_reason or gate_decision
    elif gate_decision == "unknown_review":
        if _contains_template_error(error_type, error_message, gate_reason, normalized_status):
            feedback_signal = TEMPLATE_NEGATIVE_SIGNAL
            feedback_reason = gate_reason or "unknown_template_error"
            punish_template = True
        else:
            feedback_signal = INSUFFICIENT_DATA_NEUTRAL
            feedback_reason = gate_reason or "unknown_conservative_neutral"

    return TemplateFeedbackRecord(
        schema_version=SCHEMA_VERSION,
        result_id=_text_or_none(row.get("result_id") or original.get("result_id")),
        template_id=template_id,
        template_signature=template_signature,
        feedback_signal=feedback_signal,
        feedback_reason=feedback_reason,
        gate_decision=gate_decision,
        gate_reason=gate_reason,
        punish_template=punish_template,
        alpha_id=_text_or_none(row.get("alpha_id") or original.get("alpha_id")),
        candidate_hash=_text_or_none(row.get("candidate_hash") or original.get("candidate_hash")),
        expression_hash=_text_or_none(row.get("expression_hash") or original.get("expression_hash")),
        family_hash=_text_or_none(row.get("family_hash") or original.get("family_hash")),
        expression=_text_or_none(row.get("expression") or original.get("expression")),
        source_file=_text_or_none(original.get("source_file") or row.get("source_file")),
        row=dict(row),
    )


def aggregate_template_feedback(
    rows: Iterable[Mapping[str, Any]],
    *,
    queue_index: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    enriched = [_merge_join_sources(row, queue_index or {}) for row in rows]
    feedback = [classify_template_feedback(row) for row in enriched]
    buckets: dict[tuple[str, str], list[TemplateFeedbackRecord]] = defaultdict(list)
    for record in feedback:
        buckets[(record.template_id, record.template_signature)].append(record)

    scorecards = [
        _build_scorecard(template_id, template_signature, records)
        for (template_id, template_signature), records in sorted(buckets.items())
    ]
    return [record.to_dict() for record in feedback], [scorecard.to_dict() for scorecard in scorecards]


def compute_template_score(scorecard: TemplateScorecard | Mapping[str, Any]) -> float:
    values = scorecard if isinstance(scorecard, Mapping) else scorecard.to_dict()
    score = 50.0
    score += int(values.get("positive_signal_count") or 0) * 8
    score += int(values.get("weak_positive_signal_count") or 0) * 3
    score -= int(values.get("template_negative_signal_count") or 0) * 8
    score -= int(values.get("alpha_negative_signal_count") or 0) * 2
    score += _metric_bonus(values.get("avg_fitness"), low=0.0, high=2.0, points=8)
    score += _metric_bonus(values.get("avg_sharpe"), low=0.0, high=2.5, points=8)
    turnover = _number(values.get("avg_turnover"))
    if turnover is not None and (turnover < 0.01 or turnover > 0.70):
        score -= 5
    drawdown = _number(values.get("avg_drawdown"))
    if drawdown is not None and drawdown > 0.20:
        score -= min(8, (drawdown - 0.20) * 20)
    return round(_clamp(score, 0.0, 100.0), 6)


def assign_template_status(scorecard: TemplateScorecard | Mapping[str, Any]) -> str:
    values = scorecard if isinstance(scorecard, Mapping) else scorecard.to_dict()
    simulated = int(values.get("simulated_records") or 0)
    total = int(values.get("total_records") or 0)
    positive = int(values.get("positive_signal_count") or 0)
    weak_positive = int(values.get("weak_positive_signal_count") or 0)
    template_negative = int(values.get("template_negative_signal_count") or 0)
    alpha_negative = int(values.get("alpha_negative_signal_count") or 0)
    neutral = int(values.get("lifecycle_neutral_count") or 0) + int(values.get("insufficient_data_neutral_count") or 0)

    if simulated == 0 or neutral == total:
        return "insufficient_evidence"
    if template_negative >= 3 and template_negative >= positive + weak_positive:
        return "retired"
    if simulated >= 3 and template_negative + alpha_negative > positive + weak_positive:
        return "cooldown"
    if simulated >= 2 and positive > template_negative + alpha_negative:
        return "active"
    if positive + weak_positive >= 1:
        return "experimental"
    if simulated < 2:
        return "insufficient_evidence"
    return "cooldown"


def build_template_feedback(
    rows: Iterable[Mapping[str, Any]],
    *,
    queue_rows: Iterable[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    row_list = list(rows)
    queue_index = build_queue_index(queue_rows or [])
    feedback, scorecards = aggregate_template_feedback(row_list, queue_index=queue_index)
    active = [row for row in scorecards if row["template_status"] == "active"]
    cooldown = [row for row in scorecards if row["template_status"] == "cooldown"]
    retired = [row for row in scorecards if row["template_status"] == "retired"]
    insufficient = [row for row in scorecards if row["template_status"] == "insufficient_evidence"]
    return {
        "feedback_records": feedback,
        "scorecards": scorecards,
        "active_pool": active,
        "cooldown_pool": cooldown,
        "retired_pool": retired,
        "insufficient_evidence_pool": insufficient,
        "summary": summarize_feedback(row_list, feedback, scorecards),
    }


def build_queue_index(rows: Iterable[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    index: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        for key in ("queue_id", "candidate_id"):
            value = _text(row.get(key))
            if value and value not in index:
                index[value] = row
    return index


def identify_template(row: Mapping[str, Any]) -> tuple[str, str]:
    original = _original(row)
    for source in (row, original):
        template_id = _text(source.get("template_id"))
        if template_id and template_id.lower() not in {"tpl_unknown", "unknown", "none", "null"}:
            signature = _text(source.get("template_signature")) or derive_template_signature(source)
            return template_id, signature
    signature = derive_template_signature(row)
    return "tplsig_" + _sha256_short(signature), signature


def derive_template_signature(row: Mapping[str, Any]) -> str:
    original = _original(row)
    expression = (
        row.get("normalized_expression")
        or original.get("normalized_expression")
        or row.get("expression")
        or original.get("expression")
        or ""
    )
    settings = _settings_from(row, original)
    raw_payload = original.get("raw_payload")
    field_family = None
    if isinstance(raw_payload, Mapping):
        field_family = raw_payload.get("field_family")
    field_family = field_family or original.get("field_family") or row.get("field_family")
    try:
        return family_key(expression, settings, field_family=field_family)
    except Exception:
        normalized = normalize_expression(expression)
        normalized = re.sub(r"\b[a-z][a-z0-9_]*_[a-z0-9_]+\b", "FIELD", normalized)
        return f"family:v2|structure={normalized or 'unknown'}"


def summarize_feedback(
    input_rows: Sequence[Mapping[str, Any]],
    feedback_records: Sequence[Mapping[str, Any]],
    scorecards: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    signal_counts = Counter(row.get("feedback_signal") for row in feedback_records)
    status_counts = Counter(row.get("template_status") for row in scorecards)
    excluded = signal_counts.get(LIFECYCLE_NEUTRAL, 0) + signal_counts.get(INSUFFICIENT_DATA_NEUTRAL, 0)
    return {
        "total_rows_read": len(input_rows),
        "total_templates_found": len(scorecards),
        "status_distribution": dict(sorted(status_counts.items())),
        "feedback_signal_distribution": dict(sorted(signal_counts.items())),
        "rows_excluded_from_punishment": excluded,
        "submit_alpha_performed": False,
    }


def _build_scorecard(template_id: str, template_signature: str, records: list[TemplateFeedbackRecord]) -> TemplateScorecard:
    total = len(records)
    gate_counts = Counter(record.gate_decision for record in records)
    signal_counts = Counter(record.feedback_signal for record in records)
    rows = [record.row for record in records]
    simulated_rows = [
        row for row in rows if classify_template_feedback(row).feedback_signal not in {LIFECYCLE_NEUTRAL, INSUFFICIENT_DATA_NEUTRAL}
    ]

    scorecard = TemplateScorecard(
        schema_version=SCHEMA_VERSION,
        template_id=template_id,
        template_signature=template_signature,
        total_records=total,
        simulated_records=len(simulated_rows),
        submit_review_count=gate_counts.get("submit_review", 0),
        quality_reject_count=gate_counts.get("quality_reject", 0),
        retry_or_ignore_count=gate_counts.get("retry_or_ignore", 0),
        insufficient_data_count=gate_counts.get("insufficient_data", 0),
        positive_signal_count=signal_counts.get(POSITIVE_SIGNAL, 0),
        weak_positive_signal_count=signal_counts.get(WEAK_POSITIVE_SIGNAL, 0),
        template_negative_signal_count=signal_counts.get(TEMPLATE_NEGATIVE_SIGNAL, 0),
        alpha_negative_signal_count=signal_counts.get(ALPHA_NEGATIVE_SIGNAL, 0),
        lifecycle_neutral_count=signal_counts.get(LIFECYCLE_NEUTRAL, 0),
        insufficient_data_neutral_count=signal_counts.get(INSUFFICIENT_DATA_NEUTRAL, 0),
        avg_sharpe=_average_metric(simulated_rows, "sharpe"),
        avg_fitness=_average_metric(simulated_rows, "fitness"),
        avg_turnover=_average_metric(simulated_rows, "turnover"),
        avg_returns=_average_metric(simulated_rows, "returns"),
        avg_drawdown=_average_metric(simulated_rows, "drawdown"),
        top_error_types=_top_counter(_collect_values(rows, "error_type")),
        top_warning_types=_top_counter(_collect_warnings(rows)),
        source_file_distribution=_top_counter(_collect_source_files(records), limit=10),
        last_seen_at_utc=_last_seen(rows),
    )
    best = _best_row(simulated_rows)
    if best:
        best_original = _original(best)
        scorecard.best_alpha_id = _text_or_none(best.get("alpha_id") or best_original.get("alpha_id"))
        scorecard.best_expression = _text_or_none(best.get("expression") or best_original.get("expression"))
        scorecard.best_fitness = _number(_value(best, "fitness"))
        scorecard.best_sharpe = _number(_value(best, "sharpe"))
    scorecard.template_score = compute_template_score(scorecard)
    scorecard.confidence_score = _confidence_score(scorecard.simulated_records)
    scorecard.template_status = assign_template_status(scorecard)
    scorecard.exploitation_priority = _priority(scorecard.template_score, scorecard.confidence_score)
    scorecard.exploration_priority = round(_clamp((100 - scorecard.template_score) / 100 * (1 - scorecard.confidence_score), 0, 1), 6)
    scorecard.mutation_priority = round(
        _clamp((scorecard.template_score / 100) * (1 - min(scorecard.template_negative_signal_count, 3) / 3), 0, 1),
        6,
    )
    return scorecard


def _merge_join_sources(row: Mapping[str, Any], queue_index: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    merged = dict(row)
    original = _original(row)
    queue_id = _text(original.get("queue_id") or row.get("queue_id"))
    candidate_id = _text(original.get("candidate_id") or row.get("candidate_id"))
    joined = queue_index.get(queue_id) or queue_index.get(candidate_id)
    if joined:
        joined_data = dict(joined)
        for key, value in joined_data.items():
            merged.setdefault(key, value)
        merged_original = dict(original)
        for key, value in joined_data.items():
            merged_original.setdefault(key, value)
        merged["original_record"] = merged_original
    return merged


def _contains_template_error(*parts: str) -> bool:
    text = " ".join(part for part in parts if part)
    return any(marker in text for marker in TEMPLATE_ERROR_MARKERS)


def _original(row: Mapping[str, Any]) -> Mapping[str, Any]:
    original = row.get("original_record")
    return original if isinstance(original, Mapping) else {}


def _settings_from(row: Mapping[str, Any], original: Mapping[str, Any]) -> dict[str, Any]:
    raw_payload = original.get("raw_payload")
    settings: dict[str, Any] = {}
    if isinstance(raw_payload, Mapping) and isinstance(raw_payload.get("settings"), Mapping):
        settings.update(raw_payload["settings"])
    for source in (original, row):
        for key in (
            "region",
            "universe",
            "delay",
            "neutralization",
            "decay",
            "truncation",
            "pasteurization",
            "nanHandling",
            "unitHandling",
            "language",
            "instrumentType",
        ):
            if source.get(key) is not None:
                settings[key] = source.get(key)
    return settings


def _value(row: Mapping[str, Any], key: str) -> Any:
    original = _original(row)
    if row.get(key) is not None:
        return row.get(key)
    return original.get(key)


def _average_metric(rows: Sequence[Mapping[str, Any]], key: str) -> float | None:
    values = [_number(_value(row, key)) for row in rows]
    values = [value for value in values if value is not None]
    if not values:
        return None
    return round(sum(values) / len(values), 6)


def _best_row(rows: Sequence[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    candidates = [row for row in rows if _number(_value(row, "fitness")) is not None or _number(_value(row, "sharpe")) is not None]
    if not candidates:
        return None
    return max(candidates, key=lambda row: ((_number(_value(row, "fitness")) or -999.0), (_number(_value(row, "sharpe")) or -999.0)))


def _collect_values(rows: Sequence[Mapping[str, Any]], key: str) -> list[str]:
    values: list[str] = []
    for row in rows:
        value = _text(_value(row, key))
        if value:
            values.append(value)
    return values


def _collect_warnings(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    values: list[str] = []
    for row in rows:
        warnings = row.get("warnings")
        if not isinstance(warnings, list):
            warnings = _original(row).get("warnings")
        if isinstance(warnings, list):
            values.extend(str(item) for item in warnings if str(item).strip())
    return values


def _collect_source_files(records: Sequence[TemplateFeedbackRecord]) -> list[str]:
    return [record.source_file for record in records if record.source_file]


def _top_counter(values: Iterable[str], limit: int = 5) -> dict[str, int]:
    counter = Counter(value for value in values if value)
    return dict(counter.most_common(limit))


def _last_seen(rows: Sequence[Mapping[str, Any]]) -> str | None:
    timestamps: list[str] = []
    for row in rows:
        for key in ("created_at", "imported_at"):
            value = _text(row.get(key) or _original(row).get(key))
            if value:
                timestamps.append(value)
    if not timestamps:
        return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    return max(timestamps)


def _confidence_score(simulated_records: int) -> float:
    if simulated_records <= 0:
        return 0.0
    import math

    return round(_clamp(math.log10(simulated_records + 1) / 2, 0, 1), 6)


def _priority(score: float, confidence: float) -> float:
    return round(_clamp((score / 100) * (0.5 + confidence / 2), 0, 1), 6)


def _metric_bonus(value: Any, *, low: float, high: float, points: float) -> float:
    numeric = _number(value)
    if numeric is None:
        return 0.0
    if high <= low:
        return 0.0
    return _clamp((numeric - low) / (high - low), 0.0, 1.0) * points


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


def _text_or_none(value: Any) -> str | None:
    text = _text(value)
    return text or None


def _clamp(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    return max(lower, min(upper, float(value)))


def _sha256_short(value: str, length: int = 20) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]
