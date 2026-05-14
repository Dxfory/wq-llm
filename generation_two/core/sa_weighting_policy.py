"""SuperAlpha candidate weighting policies for analysis-only reports."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence


INVERSE_VOLATILITY_PLACEHOLDER_NOTE = (
    "WorldQuant concept only: stat = generate_stats(alpha); "
    "1 / ts_std_dev(stat.returns, 252). Daily return series are not available locally, "
    "so this v1 report does not fake inverse-volatility weights."
)


def equal_weight(candidates: Sequence[Dict[str, Any]]) -> List[float]:
    count = len(candidates)
    if count <= 0:
        return []
    return [1.0 / count for _ in candidates]


def quality_weight(candidates: Sequence[Dict[str, Any]]) -> List[float]:
    values = [max(0.0, _to_float(candidate.get("quality_score")) or 0.0) for candidate in candidates]
    total = sum(values)
    if total <= 0:
        return equal_weight(candidates)
    return [value / total for value in values]


def inverse_risk_weight(candidates: Sequence[Dict[str, Any]], *, epsilon: float = 0.05) -> List[float]:
    if epsilon <= 0:
        epsilon = 0.05
    values = []
    for candidate in candidates:
        risk = _to_float(candidate.get("risk_score"))
        if risk is None or risk < 0:
            values.append(0.0)
        else:
            values.append(1.0 / (risk + epsilon))
    total = sum(values)
    if total <= 0:
        return equal_weight(candidates)
    return [value / total for value in values]


def inverse_volatility_placeholder(candidates: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "policy": "inverse_volatility_placeholder",
        "weights": [None for _ in candidates],
        "available": False,
        "note": INVERSE_VOLATILITY_PLACEHOLDER_NOTE,
    }


def policy_summary(candidates: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "equal_weight": {
            "available": True,
            "description": "All selected candidates receive 1 / n.",
        },
        "quality_weight": {
            "available": True,
            "description": "Weights are proportional to non-negative quality_score, falling back to equal weight if needed.",
        },
        "inverse_risk_weight": {
            "available": True,
            "description": "Weights are proportional to 1 / (risk_score + epsilon), falling back to equal weight if needed.",
        },
        "inverse_volatility_placeholder": inverse_volatility_placeholder(candidates),
    }


def _to_float(value: Any) -> Optional[float]:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
