"""Deterministic expression/settings hashing for sidecar result imports.

This module is intentionally pure and offline. It does not call WorldQuant,
does not touch credentials, and does not import GUI or simulator code.
"""

from __future__ import annotations

import hashlib
import json
import re
from decimal import Decimal, InvalidOperation
from typing import Any, Iterable, Mapping


SCHEMA_VERSION = "2.0"

SETTINGS_KEYS = (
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
)

DEFAULT_SETTINGS: dict[str, Any] = {
    "region": "USA",
    "universe": "TOP3000",
    "delay": 1,
    "neutralization": "SUBINDUSTRY",
    "decay": 0,
    "truncation": 0.08,
    "pasteurization": "ON",
    "nanHandling": "OFF",
    "unitHandling": "VERIFY",
    "language": "FASTEXPR",
    "instrumentType": "EQUITY",
}

_SETTING_ALIASES = {
    "nan_handling": "nanHandling",
    "nanhandling": "nanHandling",
    "unit_handling": "unitHandling",
    "unithandling": "unitHandling",
    "instrument_type": "instrumentType",
    "instrumenttype": "instrumentType",
}

_RESERVED_TOKENS = {
    "and",
    "or",
    "not",
    "if",
    "else",
    "true",
    "false",
    "nan",
    "inf",
}


def normalize_expression(expression: Any) -> str:
    """Return a conservative canonical expression string.

    The function normalizes case, removes insignificant whitespace, and
    canonicalizes simple decimal literals. It does not perform algebraic
    simplification or operand reordering.
    """

    if expression is None:
        return ""
    text = str(expression).strip().lower()
    if not text:
        return ""
    text = _canonicalize_numbers(text)
    text = re.sub(r"\s+", "", text)
    return text


def expression_hash(normalized_expression: str) -> str:
    normalized = normalize_expression(normalized_expression)
    return "expr_" + _sha256_short(f"expr:v2|{normalized}")


def hash_expression(normalized_expression: str) -> str:
    """Compatibility alias matching the V2 plan terminology."""

    return expression_hash(normalized_expression)


def canonical_settings(settings: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return canonical simulation settings used for settings_hash.

    Unknown keys, including queue_id, are ignored by design. Core deduplication
    must be based on expression plus behavior-affecting settings only.
    """

    source: dict[str, Any] = {}
    if isinstance(settings, Mapping):
        for key, value in settings.items():
            canonical_key = _SETTING_ALIASES.get(str(key), str(key))
            source[canonical_key] = value

    canonical: dict[str, Any] = {}
    for key in SETTINGS_KEYS:
        value = source.get(key, DEFAULT_SETTINGS[key])
        canonical[key] = _normalize_setting_value(key, value)
    return canonical


def settings_hash(settings: Mapping[str, Any] | None) -> str:
    canonical = canonical_settings(settings)
    payload = json.dumps(canonical, sort_keys=True, separators=(",", ":"))
    return "settings_" + _sha256_short(f"settings:v2|{payload}")


def hash_settings(settings: Mapping[str, Any] | None) -> str:
    """Compatibility alias matching the V2 plan terminology."""

    return settings_hash(settings)


def candidate_hash(expression_hash_value: str, settings_hash_value: str | None = None) -> str:
    if settings_hash_value is None:
        payload = str(expression_hash_value)
    else:
        payload = f"{expression_hash_value}|{settings_hash_value}"
    return "candh_" + _sha256_short(f"candidate:v2|{payload}")


def hash_candidate(expression_hash_value: str, settings_hash_value: str) -> str:
    """Compatibility alias matching the V2 plan terminology."""

    return candidate_hash(expression_hash_value, settings_hash_value)


def family_key(
    expression: Any,
    settings: Mapping[str, Any] | None = None,
    *,
    field_family: Iterable[str] | str | None = None,
    operator_family: Iterable[str] | None = None,
    lookback_buckets: Iterable[str] | None = None,
) -> str:
    normalized = normalize_expression(expression)
    operators = list(operator_family or extract_operators(normalized))
    fields = extract_fields(normalized, operators)
    families = _coerce_string_list(field_family) or [_classify_field_family(field) for field in fields]
    if not families:
        families = ["unknown"]
    buckets = list(lookback_buckets or extract_lookback_buckets(normalized))
    structure = _family_structure(normalized, fields, families)
    settings_part = _settings_family_part(canonical_settings(settings))
    return (
        f"family:v2|structure={structure}|operators={','.join(operators)}|"
        f"fields={','.join(sorted(set(families)))}|lookbacks={','.join(buckets)}|settings={settings_part}"
    )


def build_family_key(
    expression: Any,
    settings: Mapping[str, Any] | None = None,
    *,
    field_family: Iterable[str] | str | None = None,
    operator_family: Iterable[str] | None = None,
    lookback_buckets: Iterable[str] | None = None,
) -> str:
    """Compatibility alias matching the V2 plan terminology."""

    return family_key(
        expression,
        settings,
        field_family=field_family,
        operator_family=operator_family,
        lookback_buckets=lookback_buckets,
    )


def family_hash(
    expression: Any,
    settings: Mapping[str, Any] | None = None,
    *,
    field_family: Iterable[str] | str | None = None,
    operator_family: Iterable[str] | None = None,
    lookback_buckets: Iterable[str] | None = None,
) -> str:
    key = family_key(
        expression,
        settings,
        field_family=field_family,
        operator_family=operator_family,
        lookback_buckets=lookback_buckets,
    )
    return "family_" + _sha256_short(key)


def hash_family(family_key_value: str) -> str:
    """Hash a precomputed family key using the V2 family prefix."""

    return "family_" + _sha256_short(family_key_value)


def extract_operators(normalized_expression: str) -> list[str]:
    operators = re.findall(r"\b([a-z_][a-z0-9_]*)\s*\(", normalized_expression)
    return _unique_preserving_order(operators)


def extract_fields(normalized_expression: str, operators: Iterable[str] | None = None) -> list[str]:
    operator_set = set(operators or extract_operators(normalized_expression))
    tokens = re.findall(r"\b[a-z_][a-z0-9_]*\b", normalized_expression)
    fields: list[str] = []
    for token in tokens:
        if token in operator_set or token in _RESERVED_TOKENS:
            continue
        if re.fullmatch(r"\d+", token):
            continue
        if "_" in token or token.startswith(("anl", "mdl", "fnd", "pv", "prc", "vol")):
            fields.append(token)
    return _unique_preserving_order(fields)


def extract_lookback_buckets(normalized_expression: str) -> list[str]:
    buckets = [_lookback_bucket(float(value)) for value in re.findall(r"(?<![a-z0-9_])\d+(?:\.\d+)?(?![a-z0-9_])", normalized_expression)]
    return _unique_preserving_order(buckets)


def _canonicalize_numbers(text: str) -> str:
    def replace(match: re.Match[str]) -> str:
        raw = match.group(0)
        try:
            value = Decimal(raw)
        except InvalidOperation:
            return raw
        normalized = value.normalize()
        if normalized == normalized.to_integral():
            return str(int(normalized))
        return format(normalized, "f").rstrip("0").rstrip(".")

    return re.sub(r"(?<![a-z0-9_])\d+\.\d+(?![a-z0-9_])", replace, text)


def _sha256_short(value: str, length: int = 20) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]


def _normalize_setting_value(key: str, value: Any) -> Any:
    if key in {"delay", "decay"}:
        try:
            return int(value)
        except (TypeError, ValueError):
            return int(DEFAULT_SETTINGS[key])
    if key == "truncation":
        try:
            return float(value)
        except (TypeError, ValueError):
            return float(DEFAULT_SETTINGS[key])
    if key in {"region", "universe", "neutralization", "pasteurization", "nanHandling", "unitHandling", "language", "instrumentType"}:
        if isinstance(value, bool):
            value = "ON" if value else "OFF"
        return str(value or DEFAULT_SETTINGS[key]).strip().upper()
    return value


def _coerce_string_list(value: Iterable[str] | str | None) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value else []
    result: list[str] = []
    for item in value:
        text = str(item).strip()
        if text:
            result.append(text)
    return _unique_preserving_order(result)


def _classify_field_family(field: str) -> str:
    token = field.lower()
    if token.startswith("anl") and "cpsnormal" in token:
        return "analyst_normal_forecast"
    if token.startswith("anl") and ("q" in token or "fq" in token):
        return "analyst_quarterly_forecast"
    if token.startswith("anl"):
        return "analyst_forecast"
    if token.startswith("mdl") or "qes" in token or "score" in token or "predict" in token:
        return "model_qes_score"
    if token.startswith("fnd"):
        return "fundamental"
    if token in {"close", "open", "high", "low", "volume", "returns", "adv20", "vwap"} or token.startswith(("pv", "prc", "vol")):
        return "price_volume"
    return "unknown"


def _family_structure(normalized: str, fields: list[str], families: list[str]) -> str:
    structure = normalized
    field_to_family: dict[str, str] = {}
    for index, field in enumerate(fields):
        family = families[min(index, len(families) - 1)] if families else "unknown"
        field_to_family[field] = f"{family.upper()}_FIELD"
    for field in sorted(field_to_family, key=len, reverse=True):
        structure = re.sub(rf"\b{re.escape(field)}\b", field_to_family[field], structure)
    structure = re.sub(
        r"(?<![A-Z0-9_])\d+(?:\.\d+)?(?![A-Z0-9_])",
        lambda match: _lookback_bucket(float(match.group(0))),
        structure,
    )
    return structure


def _lookback_bucket(value: float) -> str:
    if value <= 5:
        return "LB_1_5"
    if value <= 10:
        return "LB_6_10"
    if value <= 20:
        return "LB_11_20"
    if value <= 40:
        return "LB_21_40"
    if value <= 60:
        return "LB_40_60"
    if value <= 120:
        return "LB_61_120"
    if value <= 252:
        return "LB_121_252"
    return "LB_LONG"


def _settings_family_part(settings: Mapping[str, Any]) -> str:
    decay = _decay_bucket(int(settings.get("decay", 0)))
    truncation = _truncation_bucket(float(settings.get("truncation", 0)))
    return (
        f"region:{settings.get('region')},delay:{settings.get('delay')},"
        f"neutralization:{settings.get('neutralization')},decay:{decay},truncation:{truncation}"
    )


def _decay_bucket(value: int) -> str:
    if value <= 0:
        return "DECAY_0"
    if value <= 3:
        return "DECAY_1_3"
    if value <= 8:
        return "DECAY_4_8"
    if value <= 20:
        return "DECAY_9_20"
    return "DECAY_LONG"


def _truncation_bucket(value: float) -> str:
    if value <= 0.01:
        return "TRUNC_000_001"
    if value <= 0.05:
        return "TRUNC_001_005"
    if value <= 0.10:
        return "TRUNC_005_010"
    return "TRUNC_HIGH"


def _unique_preserving_order(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result
