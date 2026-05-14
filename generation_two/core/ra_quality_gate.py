"""Analysis-only Regular Alpha quality and overfitting risk scoring."""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple


SEVERE_LABELS = {
    "malformed_expression",
    "unknown_operator",
    "submit_failed",
}

RISK_LABEL_WEIGHTS = {
    "runtime_timeout": 0.25,
    "weight_concentration": 0.18,
    "high_turnover": 0.16,
    "low_turnover": 0.14,
    "low_subuniverse": 0.16,
    "low_fitness": 0.10,
    "low_sharpe": 0.12,
    "unknown": 0.05,
}

QUALITY_LABEL_PENALTIES = {
    "low_sharpe": 0.18,
    "low_fitness": 0.14,
    "high_turnover": 0.08,
    "low_turnover": 0.08,
    "weight_concentration": 0.10,
    "low_subuniverse": 0.10,
    "runtime_timeout": 0.18,
    "submit_failed": 0.30,
    "malformed_expression": 0.45,
    "unknown_operator": 0.45,
    "unknown": 0.04,
}


def score_alpha_record(
    row: Dict[str, Any],
    *,
    feedback_labels: Optional[Sequence[str]] = None,
    elite_member: bool = False,
    min_sharpe_soft: float = 0.5,
    min_sharpe_elite: float = 1.0,
) -> Dict[str, Any]:
    """Score one historical alpha/backtest row without mutating external state."""

    labels = sorted({str(label) for label in (feedback_labels or []) if label})
    expression = _first_present(row, ("expression", "alpha_expression", "template"))
    sharpe = _to_float(row.get("sharpe"))
    fitness = _to_float(row.get("fitness"))
    returns = _to_float(row.get("returns"))
    turnover = _to_float(row.get("turnover"))
    drawdown = _to_float(row.get("drawdown") if row.get("drawdown") not in (None, "") else row.get("max_drawdown"))
    margin = _to_float(row.get("margin"))
    long_count = _to_float(row.get("longCount") if row.get("longCount") not in (None, "") else row.get("long_count"))
    short_count = _to_float(row.get("shortCount") if row.get("shortCount") not in (None, "") else row.get("short_count"))
    success = _to_bool_or_none(row.get("success"))

    reasons: List[str] = []
    warnings: List[str] = []

    quality = 0.25
    risk = 0.10

    if sharpe is None:
        warnings.append("missing Sharpe metric")
        quality -= 0.06
        risk += 0.04
    else:
        if sharpe >= min_sharpe_elite:
            quality += 0.36
            reasons.append("Sharpe meets elite threshold")
        elif sharpe >= min_sharpe_soft:
            quality += 0.24
            reasons.append("Sharpe is above soft threshold")
        elif sharpe > 0:
            quality += 0.12
            reasons.append("Sharpe is positive but below soft threshold")
        elif sharpe <= -1.0:
            quality -= 0.28
            risk += 0.20
            warnings.append("very negative Sharpe")
        else:
            quality -= 0.12
            warnings.append("non-positive Sharpe")

    if fitness is not None:
        if fitness > 0:
            quality += min(fitness, 1.5) * 0.10
            reasons.append("positive Fitness")
        else:
            quality -= 0.06
            warnings.append("non-positive Fitness")
    else:
        warnings.append("missing Fitness metric")

    if returns is not None:
        if returns > 0:
            quality += min(returns, 1.0) * 0.12
            reasons.append("positive Returns")
        else:
            quality -= 0.06
            warnings.append("non-positive Returns")
    else:
        warnings.append("missing Returns metric")

    if success is True:
        quality += 0.10
        reasons.append("successful result")
    elif success is False:
        quality -= 0.12
        risk += 0.10
        warnings.append("row marked unsuccessful")
    else:
        warnings.append("missing success status")
        risk += 0.03

    if long_count is not None and short_count is not None:
        balance = _long_short_balance(long_count, short_count)
        if balance >= 0.80:
            quality += 0.08
            reasons.append("long/short counts are balanced")
        elif balance >= 0.55:
            quality += 0.03
            warnings.append("long/short counts are moderately imbalanced")
        else:
            quality -= 0.08
            risk += 0.08
            warnings.append("long/short counts are imbalanced")
    else:
        warnings.append("missing long/short count metrics")

    if turnover is not None:
        if turnover > 0.7:
            risk += 0.12
            warnings.append("high turnover metric")
        elif turnover > 0 and turnover < 0.01:
            risk += 0.10
            warnings.append("low turnover metric")
        elif 0.01 <= turnover <= 0.7:
            quality += 0.04
            reasons.append("turnover is within broad expected range")

    if drawdown is not None and drawdown > 0:
        if returns is not None and returns > drawdown:
            quality += 0.05
            reasons.append("returns exceed drawdown")
        elif returns is not None:
            risk += 0.08
            warnings.append("drawdown is high relative to returns")

    if margin is not None and margin > 0:
        quality += min(margin, 1.0) * 0.03

    if not expression:
        quality -= 0.12
        risk += 0.08
        warnings.append("missing expression/template")
    elif not _looks_syntactically_valid(expression):
        quality -= 0.25
        risk += 0.18
        warnings.append("expression appears syntactically suspicious")
    elif _is_economically_interpretable(expression):
        quality += 0.05
        reasons.append("expression appears economically interpretable")

    if not labels:
        quality += 0.12
        reasons.append("no failure feedback labels")
    else:
        for label in labels:
            quality -= QUALITY_LABEL_PENALTIES.get(label, 0.05)
            risk += RISK_LABEL_WEIGHTS.get(label, 0.08)
        warnings.append(f"feedback labels present: {', '.join(labels)}")

    if elite_member:
        quality += 0.12
        reasons.append("present in elite seed pool")

    severe_count = len([label for label in labels if label in SEVERE_LABELS])
    if severe_count >= 2:
        risk += 0.18
        warnings.append("multiple severe failure labels")

    inverse_candidate = bool(
        sharpe is not None
        and sharpe <= -1.0
        and expression
        and _looks_syntactically_valid(expression)
        and "malformed_expression" not in labels
        and "unknown_operator" not in labels
    )
    if inverse_candidate:
        reasons.append("very negative Sharpe with syntactically valid expression")

    quality_score = _clamp01(quality)
    risk_score = _clamp01(risk)
    action = determine_action(
        sharpe=sharpe,
        quality_score=quality_score,
        risk_score=risk_score,
        labels=labels,
        alpha_id=row.get("alpha_id"),
        expression=expression,
        inverse_candidate=inverse_candidate,
        min_sharpe_soft=min_sharpe_soft,
        min_sharpe_elite=min_sharpe_elite,
    )

    return {
        "source_row_id": row.get("id", row.get("source_row_id")),
        "alpha_id": _to_str(row.get("alpha_id")),
        "expression": expression,
        "template": _to_str(row.get("template")),
        "sharpe": sharpe,
        "fitness": fitness,
        "returns": returns,
        "turnover": turnover,
        "quality_score": round(quality_score, 6),
        "risk_score": round(risk_score, 6),
        "action": action,
        "inverse_candidate": inverse_candidate,
        "feedback_labels": labels,
        "reasons": _dedupe(reasons),
        "warnings": _dedupe(warnings),
        "created_at": _to_str(row.get("created_at") or row.get("timestamp")) or _utc_now(),
    }


def determine_action(
    *,
    sharpe: Optional[float],
    quality_score: float,
    risk_score: float,
    labels: Sequence[str],
    alpha_id: Any,
    expression: str,
    inverse_candidate: bool,
    min_sharpe_soft: float,
    min_sharpe_elite: float,
) -> str:
    label_set = set(labels)
    if "malformed_expression" in label_set or "unknown_operator" in label_set:
        return "reject"
    if "submit_failed" in label_set and not alpha_id:
        return "reject"
    if sharpe is not None and sharpe <= -1.0 and not inverse_candidate:
        return "reject"
    if len([label for label in label_set if label in SEVERE_LABELS]) >= 2:
        return "reject"
    if sharpe is not None and sharpe <= -1.5 and not inverse_candidate:
        return "reject"
    if (
        (sharpe is not None and sharpe >= min_sharpe_elite) or quality_score >= 0.78
    ) and risk_score <= 0.45 and expression and not (label_set & {"submit_failed", "runtime_timeout"}):
        return "elite_seed_candidate"
    if sharpe is not None and sharpe >= min_sharpe_soft and quality_score >= 0.52 and risk_score <= 0.75:
        return "mutate_heavy"
    if sharpe is not None and sharpe > 0 and risk_score <= 0.80:
        return "mutate_light"
    return "observe"


def load_feedback_labels(path: str) -> Dict[Tuple[str, str], Set[str]]:
    labels: Dict[Tuple[str, str], Set[str]] = {}
    if not path:
        return labels
    try:
        with open(path, "r", encoding="utf-8") as handle:
            lines = handle.readlines()
    except FileNotFoundError:
        return labels
    for line in lines:
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        label = record.get("failure_label")
        if not label:
            continue
        for key in _feedback_keys(record):
            labels.setdefault(key, set()).add(str(label))
    return labels


def labels_for_row(row: Dict[str, Any], feedback_index: Dict[Tuple[str, str], Set[str]]) -> List[str]:
    combined: Set[str] = set()
    for key in _feedback_keys(row):
        combined.update(feedback_index.get(key, set()))
    return sorted(combined)


def load_elite_members(path: Optional[str]) -> Set[Tuple[str, str]]:
    members: Set[Tuple[str, str]] = set()
    if not path:
        return members
    try:
        with open(path, "r", encoding="utf-8") as handle:
            lines = handle.readlines()
    except FileNotFoundError:
        return members
    for line in lines:
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        for key_name in ("source_row_id", "id"):
            if record.get(key_name) not in (None, ""):
                members.add(("row", str(record.get(key_name))))
        if record.get("alpha_id") not in (None, ""):
            members.add(("alpha", str(record.get("alpha_id"))))
    return members


def is_elite_member(row: Dict[str, Any], elite_members: Set[Tuple[str, str]]) -> bool:
    return any(key in elite_members for key in _feedback_keys(row))


def _feedback_keys(record: Dict[str, Any]) -> List[Tuple[str, str]]:
    keys: List[Tuple[str, str]] = []
    row_id = record.get("source_row_id", record.get("id"))
    alpha_id = record.get("alpha_id")
    if row_id not in (None, ""):
        keys.append(("row", str(row_id)))
    if alpha_id not in (None, ""):
        keys.append(("alpha", str(alpha_id)))
    return keys


def _long_short_balance(long_count: float, short_count: float) -> float:
    total = abs(long_count) + abs(short_count)
    if total <= 0:
        return 0.0
    return min(abs(long_count), abs(short_count)) / max(abs(long_count), abs(short_count))


def _looks_syntactically_valid(expression: str) -> bool:
    text = str(expression or "").strip()
    if not text:
        return False
    if text.count("(") != text.count(")"):
        return False
    if re.search(r"\b(OPERATOR\d*|DATA_FIELD\d*)\b", text, flags=re.IGNORECASE):
        return False
    if re.search(r"\bunknown_operator\b", text, flags=re.IGNORECASE):
        return False
    return True


def _is_economically_interpretable(expression: str) -> bool:
    text = str(expression or "").lower()
    return any(
        token in text
        for token in (
            "anl",
            "annual_basic",
            "eps",
            "sales",
            "revenue",
            "roe",
            "roa",
            "cashflow",
            "margin",
            "debt",
            "risk",
            "value",
            "book",
            "volume",
            "return",
            "close",
            "open",
        )
    )


def _first_present(row: Dict[str, Any], names: Iterable[str]) -> str:
    for name in names:
        value = row.get(name)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _to_float(value: Any) -> Optional[float]:
    if value in (None, ""):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(result):
        return None
    return result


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


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _dedupe(values: Iterable[str]) -> List[str]:
    result: List[str] = []
    seen = set()
    for value in values:
        if value and value not in seen:
            seen.add(value)
            result.append(value)
    return result


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
