"""Conservative expression validation for Alpha Factory candidates."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from generation_two.alpha_factory.common import CONFIG_DIR, parse_simple_yaml


SAFE_OPERATORS = {
    "abs",
    "add",
    "divide",
    "inverse",
    "log",
    "max",
    "min",
    "multiply",
    "rank",
    "scale",
    "sign",
    "sqrt",
    "subtract",
    "ts_arg_max",
    "ts_arg_min",
    "ts_delta",
    "ts_max",
    "ts_mean",
    "ts_min",
    "ts_rank",
    "ts_std_dev",
    "ts_sum",
    "ts_zscore",
    "winsorize",
    "zscore",
}
UNARY_OPERATORS = {"rank", "zscore", "log", "sqrt", "abs", "sign", "inverse", "scale", "winsorize"}
BINARY_MIN_OPERATORS = {
    "add",
    "subtract",
    "multiply",
    "divide",
    "max",
    "min",
    "ts_delta",
    "ts_max",
    "ts_mean",
    "ts_min",
    "ts_rank",
    "ts_std_dev",
    "ts_sum",
    "ts_zscore",
    "ts_arg_max",
    "ts_arg_min",
}


@dataclass(frozen=True)
class ValidationResult:
    is_valid: bool
    reasons: list[str]
    operators: list[str]
    fields: list[str]
    lookbacks: list[int]


def validate_expression(expression: str, config_dir: Path = CONFIG_DIR) -> ValidationResult:
    reasons: list[str] = []
    expression = (expression or "").strip()
    if not expression:
        reasons.append("missing_expression")
        return ValidationResult(False, reasons, [], [], [])
    if "OPERATOR" in expression:
        reasons.append("unreplaced_operator_placeholder")
    if "DATA_FIELD" in expression:
        reasons.append("unreplaced_data_field_placeholder")
    if not _balanced_parentheses(expression):
        reasons.append("unbalanced_parentheses")

    blacklist = parse_simple_yaml(config_dir / "blacklist.yaml")
    blacklisted = set(str(item) for item in blacklist.get("operators", []))
    prefixes = tuple(str(item) for item in blacklist.get("operator_prefixes", []))
    unsafe_field_markers = tuple(str(item).lower() for item in blacklist.get("unsafe_event_field_markers", []))

    operators = parse_operators(expression)
    fields = parse_fields(expression, operators)
    lookbacks = parse_lookbacks(expression)

    for operator in operators:
        if operator in blacklisted or operator.startswith(prefixes):
            reasons.append(f"blacklisted_operator:{operator}")
        elif operator.startswith("ts_") and operator not in SAFE_OPERATORS:
            reasons.append(f"unknown_ts_operator:{operator}")
        elif operator not in SAFE_OPERATORS:
            reasons.append(f"unknown_operator:{operator}")

    for operator, arg_count in _top_level_call_arg_counts(expression):
        if operator in UNARY_OPERATORS and arg_count != 1:
            reasons.append(f"malformed_unary_call:{operator}")
        if operator in BINARY_MIN_OPERATORS and arg_count < 2:
            reasons.append(f"missing_input_call:{operator}")

    for field in fields:
        lower = field.lower()
        if any(marker in lower for marker in unsafe_field_markers):
            reasons.append(f"unsafe_event_field:{field}")

    return ValidationResult(not reasons, sorted(set(reasons)), operators, fields, lookbacks)


def parse_operators(expression: str) -> list[str]:
    return sorted(set(match.group(1) for match in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", expression or "")))


def parse_fields(expression: str, operators: list[str] | None = None) -> list[str]:
    operator_set = set(operators or parse_operators(expression))
    tokens = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", expression or ""))
    fields = [
        token
        for token in tokens
        if token not in operator_set and not token.startswith("OPERATOR") and not token.startswith("DATA_FIELD")
    ]
    return sorted(fields)


def parse_lookbacks(expression: str) -> list[int]:
    values: list[int] = []
    for token in re.findall(r"(?<![A-Za-z_])\b\d+\b(?![A-Za-z_])", expression or ""):
        try:
            values.append(int(token))
        except ValueError:
            continue
    return sorted(set(values))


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


def _top_level_call_arg_counts(expression: str) -> list[tuple[str, int]]:
    counts: list[tuple[str, int]] = []
    for match in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", expression or ""):
        operator = match.group(1)
        start = match.end()
        end = _matching_close(expression, start - 1)
        if end is None:
            continue
        args = expression[start:end]
        counts.append((operator, _count_top_level_args(args)))
    return counts


def _matching_close(expression: str, open_index: int) -> int | None:
    depth = 0
    for index in range(open_index, len(expression)):
        char = expression[index]
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return index
    return None


def _count_top_level_args(args: str) -> int:
    if not args.strip():
        return 0
    depth = 0
    count = 1
    for char in args:
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == "," and depth == 0:
            count += 1
    return count
