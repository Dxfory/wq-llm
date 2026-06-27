"""Sidecar semantic checks for alpha candidate expressions.

This is not a full WorldQuant compiler. It catches known semantic risk
patterns before a candidate reaches manual simulation planning.
"""

from __future__ import annotations

import re
from typing import Any, Iterable


OPERATOR_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
TOKEN_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
NUMERIC_LITERAL_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$")

BOOLEAN_OPERATORS = {"and", "or", "not"}
COMPARISON_OPERATORS = {"equal", "greater", "less"}
NUMERIC_WRAPPERS = {
    "abs",
    "log",
    "normalize",
    "rank",
    "reverse",
    "sqrt",
    "ts_delta",
    "ts_max",
    "ts_mean",
    "ts_min",
    "ts_rank",
    "ts_std_dev",
    "ts_sum",
    "ts_zscore",
    "zscore",
}
FORBIDDEN_TERMS = {
    "bucket",
    "power",
    "quantile",
    "self_corr",
    "signed_power",
    "trade_when",
    "ts_backfill",
}
FORBIDDEN_PREFIXES = ("group_", "reduce_", "vec_")
DEFAULT_INVALID_FIELDS = {"fnd44_cashflow_accruals"}
MODEL_QES_MARKERS = ("model", "mdl", "qes", "sinc", "score", "predict")
KNOWN_FIELD_FAMILIES = {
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
    "unknown",
}


def validate_semantic_expression(
    expression: Any,
    *,
    invalid_fields: Iterable[str] | None = None,
) -> dict[str, Any]:
    text = str(expression or "").strip()
    reasons: list[str] = []
    warnings: list[str] = []
    invalid_field_set = {str(field).lower() for field in (invalid_fields or DEFAULT_INVALID_FIELDS)}

    if not text:
        reasons.append("missing_expression")
        return _result(text, reasons, warnings)

    tokens = {token.lower() for token in TOKEN_RE.findall(text)}
    calls = _function_calls(text)
    operators = [operator.lower() for operator, _ in calls]

    if not _balanced_parentheses(text):
        reasons.append("malformed_parentheses")

    for field in sorted(invalid_field_set):
        if field in tokens:
            reasons.append(f"invalid_field:{field}")

    for term in sorted(FORBIDDEN_TERMS):
        if term in tokens:
            reasons.append(f"forbidden_term:{term}")

    for token in sorted(tokens):
        for prefix in FORBIDDEN_PREFIXES:
            if token.startswith(prefix):
                reasons.append(f"forbidden_prefix:{prefix}*")

    boolean_ops = [operator for operator in operators if operator in BOOLEAN_OPERATORS]
    comparison_ops = [operator for operator in operators if operator in COMPARISON_OPERATORS]
    for operator in boolean_ops:
        reasons.append(f"boolean_operator_used_as_numeric_signal:{operator}")
    for operator in comparison_ops:
        if "if_else" not in operators:
            reasons.append(f"comparison_operator_used_as_numeric_signal:{operator}")

    if boolean_ops and any(operator in NUMERIC_WRAPPERS for operator in operators):
        for wrapper in sorted({operator for operator in operators if operator in NUMERIC_WRAPPERS}):
            reasons.append(f"numeric_wrapper_around_boolean_signal:{wrapper}")

    for operator, args_text in calls:
        op = operator.lower()
        args = _split_top_level_args(args_text)
        if op in BOOLEAN_OPERATORS and any(_is_numeric_literal(arg) for arg in args):
            reasons.append(f"boolean_gate_with_numeric_literal:{op}")
        if op == "not" and len(args) != 1:
            reasons.append("malformed_call:not")
        if op in {"and", "or"} and len(args) < 2:
            reasons.append(f"malformed_call:{op}")

    fields = _field_tokens(tokens, operators)
    if fields and all(_is_model_qes_field(field) for field in fields):
        warnings.append("model_qes_pure_signal_review_required")

    return _result(text, reasons, warnings)


def validate_semantic_candidate(
    record: dict[str, Any],
    *,
    invalid_fields: Iterable[str] | None = None,
) -> dict[str, Any]:
    expression = _candidate_expression(record)
    result = validate_semantic_expression(expression, invalid_fields=invalid_fields)
    family = _normalize_family(
        record.get("field_family")
        or record.get("primary_field_family")
        or record.get("primary_field_family_slug")
    )
    warnings = list(result["warnings"])
    if family == "model_qes_score" and "model_qes_pure_signal_review_required" not in warnings:
        warnings.append("model_qes_pure_signal_review_required")
    elif family and family not in KNOWN_FIELD_FAMILIES:
        warnings.append(f"unknown_field_family_review_required:{family}")

    status = "blocked" if result["reasons"] else ("review" if warnings else "pass")
    return {
        "candidate_id": record.get("candidate_id") or record.get("plan_id") or record.get("queue_id"),
        "plan_id": record.get("plan_id"),
        "queue_id": record.get("queue_id"),
        "source_alpha_id": record.get("source_alpha_id"),
        "expression": expression,
        "status": status,
        "reasons": result["reasons"],
        "warnings": _dedupe_ordered(warnings),
        "field_family": family or None,
        "manual_review_required": True,
        "auto_submit_allowed": False,
        "auto_simulate_allowed": False,
        "do_not_submit_directly": True,
        "semantic_validator_version": "semantic_alpha_validator_v1",
    }


def _result(expression: str, reasons: list[str], warnings: list[str]) -> dict[str, Any]:
    unique_reasons = _dedupe_ordered(reasons)
    unique_warnings = _dedupe_ordered(warnings)
    status = "blocked" if unique_reasons else ("review" if unique_warnings else "pass")
    return {
        "expression": expression,
        "status": status,
        "reasons": unique_reasons,
        "warnings": unique_warnings,
        "semantic_validator_version": "semantic_alpha_validator_v1",
    }


def _candidate_expression(record: dict[str, Any]) -> str:
    for key in ("proposed_variant_expression", "expression", "template"):
        value = record.get(key)
        if value:
            return str(value).strip()
    return ""


def _normalize_family(value: Any) -> str:
    if not value:
        return ""
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def _function_calls(expression: str) -> list[tuple[str, str]]:
    calls: list[tuple[str, str]] = []
    for match in OPERATOR_RE.finditer(expression):
        operator = match.group(1)
        open_index = expression.find("(", match.start())
        close_index = _matching_paren_index(expression, open_index)
        if close_index is not None:
            calls.append((operator, expression[open_index + 1 : close_index]))
    return calls


def _split_top_level_args(args_text: str) -> list[str]:
    args: list[str] = []
    start = 0
    depth = 0
    for index, char in enumerate(args_text):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == "," and depth == 0:
            args.append(args_text[start:index].strip())
            start = index + 1
    tail = args_text[start:].strip()
    if tail:
        args.append(tail)
    return args


def _matching_paren_index(text: str, open_index: int) -> int | None:
    if open_index < 0 or open_index >= len(text) or text[open_index] != "(":
        return None
    depth = 0
    for index in range(open_index, len(text)):
        if text[index] == "(":
            depth += 1
        elif text[index] == ")":
            depth -= 1
            if depth == 0:
                return index
    return None


def _balanced_parentheses(expression: str) -> bool:
    depth = 0
    for char in expression:
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def _is_numeric_literal(value: str) -> bool:
    return bool(NUMERIC_LITERAL_RE.match(value.strip()))


def _field_tokens(tokens: set[str], operators: list[str]) -> list[str]:
    reserved = set(operators) | {
        "nan",
        "true",
        "false",
        "if_else",
    }
    return sorted(token for token in tokens if token not in reserved and not _is_numeric_literal(token))


def _is_model_qes_field(field: str) -> bool:
    return any(marker in field for marker in MODEL_QES_MARKERS)


def _dedupe_ordered(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result
