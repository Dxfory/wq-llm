"""Unified sidecar field-family classifier for WorldQuant field names."""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Sequence, Tuple


UNKNOWN = "unknown"

CANONICAL_FAMILIES: Tuple[str, ...] = (
    "analyst_quarterly_forecast",
    "analyst_yearly_forecast",
    "analyst_balance_sheet_forecast",
    "analyst_normal_forecast",
    "earnings_surprise",
    "quality_profitability",
    "value_valuation",
    "growth",
    "financial_strength",
    "risk_credit_score",
    "innovation_score",
    "annual_fundamental",
    "actual_value_fundamental",
    "price_volume",
    "model_qes_score",
    "esg_policy",
    "environmental_social",
    UNKNOWN,
)

_KNOWN_FAMILIES = tuple(family for family in CANONICAL_FAMILIES if family != UNKNOWN)

# Ordered from most-specific to broadest. The first match wins.
_RULES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("esg_policy", ("anti_pollution_policy",)),
    ("earnings_surprise", ("pred_surps", "surprise")),
    ("actual_value_fundamental", ("anl14", "actual")),
    ("analyst_balance_sheet_forecast", ("anl10_bpsfq", "anl10_bpsfy", "anl10_bpsff")),
    ("analyst_normal_forecast", ("anl10_cpsnormal", "anl10_cpsff", "anl11")),
    ("analyst_quarterly_forecast", ("anl10_cpsfq",)),
    ("analyst_yearly_forecast", ("anl10_cpsfy",)),
    ("model_qes_score", ("mdl", "model", "qes", "sinc", "predict")),
    ("risk_credit_score", ("credit_risk", "risk", "default")),
    ("innovation_score", ("anl10_cpsinnovate", "cpsinnovate", "innovate", "cpsinnovation", "innovation")),
    ("financial_strength", ("annual_current_liabilities", "annual_accrued_liabilities", "annual_liabilities", "annual_liability", "annual_debt", "annual_leverage", "annual_solvency")),
    ("quality_profitability", ("annual_earnings", "annual_ebit", "annual_ebitda", "annual_profit", "annual_cashflow", "annual_accrual", "annual_margin")),
    ("annual_fundamental", ("annual_basic", "annual", "fnd")),
    ("environmental_social", ("pollution", "environmental", "social", "governance")),
    ("financial_strength", ("debt", "leverage", "liquidity", "current_ratio", "coverage", "solvency")),
    ("quality_profitability", ("roe", "roa", "ebitda", "ebit", "cashflow", "accrual", "profit", "margin", "cfps")),
    ("value_valuation", ("bvps", "book", "value", "valuation", "yield", "nav")),
    ("growth", ("sales_growth", "revenue_growth", "growth")),
    ("price_volume", ("close", "open", "high", "low", "volume", "vwap", "return", "price")),
)


def classify_field_family(field_name: str) -> str:
    """Return the canonical field-family label for one field name."""
    normalized = _normalize_field_name(field_name)
    if not normalized:
        return UNKNOWN
    tokens = tuple(token for token in normalized.split("_") if token)
    for family, patterns in _RULES:
        if any(_matches_pattern(normalized, tokens, pattern) for pattern in patterns):
            return family
    return UNKNOWN


def classify_many_fields(fields: List[str]) -> List[str]:
    """Classify field names in input order."""
    return [classify_field_family(field) for field in fields]


def primary_field_family(fields: List[str]) -> str:
    """Choose the most frequent known family, with canonical-order tie break."""
    families = [family for family in classify_many_fields(fields) if family != UNKNOWN]
    if not families:
        return UNKNOWN
    counts = Counter(families)
    max_count = max(counts.values())
    for family in CANONICAL_FAMILIES:
        if family != UNKNOWN and counts.get(family) == max_count:
            return family
    return UNKNOWN


def audit_field_families(fields: List[str]) -> Dict[str, object]:
    """Return coverage and action hints for a set of field names."""
    classified = classify_many_fields(fields)
    total = len(fields)
    unknown_examples = []
    for field, family in zip(fields, classified):
        if family == UNKNOWN and field not in unknown_examples:
            unknown_examples.append(field)
        if len(unknown_examples) >= 10:
            break
    known_count = sum(1 for family in classified if family != UNKNOWN)
    unknown_count = total - known_count
    unknown_ratio = round(unknown_count / total, 6) if total else 0.0
    return {
        "total_fields": total,
        "known_count": known_count,
        "unknown_count": unknown_count,
        "unknown_ratio": unknown_ratio,
        "family_distribution": _ordered_distribution(classified),
        "unknown_examples": unknown_examples,
        "recommended_actions": _recommended_actions(total, unknown_count, unknown_ratio),
    }


def _normalize_field_name(field_name: str) -> str:
    if field_name is None:
        return ""
    return str(field_name).strip().lower()


def _matches_pattern(field: str, tokens: Sequence[str], pattern: str) -> bool:
    if "_" in pattern:
        return pattern in field
    return pattern in tokens or field.startswith(pattern)


def _ordered_distribution(families: Sequence[str]) -> Dict[str, int]:
    counts = Counter(families)
    return {family: counts[family] for family in CANONICAL_FAMILIES if counts.get(family)}


def _recommended_actions(total: int, unknown_count: int, unknown_ratio: float) -> List[str]:
    if total == 0:
        return ["No fields supplied; provide extracted field names before using classifier coverage."]
    if unknown_count == 0:
        return ["Classifier coverage is complete for supplied fields."]
    actions = ["Review unknown_examples and add only evidence-backed field patterns."]
    if unknown_ratio >= 0.25:
        actions.append("Unknown ratio is high; audit upstream field extraction before generation integration.")
    return actions
