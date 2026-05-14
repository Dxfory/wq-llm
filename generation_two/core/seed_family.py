"""Seed-family parsing and dedup utilities for analysis-only elite pools."""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


RESERVED_WORDS = {
    "and",
    "false",
    "if",
    "inf",
    "nan",
    "none",
    "not",
    "or",
    "true",
}

QUALITY_TAGS = {"elite", "excellent", "spectacular"}
COMMON_LOOKBACKS = (1, 2, 3, 5, 10, 20, 30, 60, 90, 120, 180, 252)


def extract_operators(expression: str) -> List[str]:
    if not isinstance(expression, str):
        return []
    operators: List[str] = []
    for match in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", expression):
        name = match.group(1).lower()
        if name.upper().startswith(("OPERATOR", "DATA_FIELD")):
            continue
        operators.append(name)
    return operators


def extract_lookbacks(expression: str) -> List[int]:
    if not isinstance(expression, str):
        return []
    lookbacks: List[int] = []
    for match in re.finditer(r"(?<![A-Za-z0-9_])-?\d+(?![A-Za-z0-9_])", expression):
        try:
            value = int(match.group(0))
        except ValueError:
            continue
        if value > 0:
            lookbacks.append(value)
    return lookbacks


def extract_fields(expression: str) -> List[str]:
    if not isinstance(expression, str):
        return []
    operators = set(extract_operators(expression))
    fields: List[str] = []
    seen = set()
    for match in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", expression):
        token = match.group(1)
        lower = token.lower()
        if lower in operators or lower in RESERVED_WORDS:
            continue
        if token.upper().startswith(("OPERATOR", "DATA_FIELD")):
            continue
        if match.end() < len(expression) and expression[match.end() :].lstrip().startswith("("):
            continue
        if lower not in seen:
            fields.append(token)
            seen.add(lower)
    return fields


def infer_field_family(field_name: str) -> str:
    text = str(field_name or "").lower()
    if text.startswith("anl10_cpsfq"):
        return "analyst quarterly forecast"
    if text.startswith("anl10_cpsfy"):
        return "analyst yearly forecast"
    if text.startswith("anl10_bpsfq"):
        return "analyst quarterly balance-sheet forecast"
    if text.startswith("anl10_bpsfy"):
        return "analyst yearly balance-sheet forecast"
    if text.startswith("anl10_bpsff"):
        return "analyst balance-sheet forecast"
    if text.startswith("anl10_cpsnormal"):
        return "analyst normal forecast"
    if text.startswith("anl10_cpsinnovation"):
        return "innovation score"
    if text.startswith("anl14"):
        return "actual/value/fundamental actual"
    if text.startswith("annual_basic"):
        return "annual fundamental"
    if text.startswith("mdl140"):
        return "model/qes score"
    if "credit_risk" in text or "risk" in text:
        return "risk/credit score"
    if "qes" in text or "sinc" in text:
        return "model/qes score"
    if _contains_any(text, ("debt", "leverage", "liquidity", "current_ratio")):
        return "financial strength"
    if _contains_any(text, ("eps", "pred_surps", "surprise")):
        return "earnings surprise"
    if _contains_any(text, ("sales", "revenue", "growth")):
        return "growth"
    if _contains_any(text, ("roe", "roa", "ebit", "ebitda", "cashflow", "profit", "margin")):
        return "quality/profitability"
    if _contains_any(text, ("bvps", "book", "value", "valuation", "yield")):
        return "value/valuation"
    if _contains_any(text, ("close", "open", "high", "low", "volume", "vwap", "return")):
        return "price/volume"
    return "unknown"


def infer_template_family(expression: str) -> str:
    operators = extract_operators(expression)
    if not operators:
        return "unknown"
    op_set = set(operators)
    if {"ts_corr", "ts_covariance", "ts_regression"} & op_set:
        return "pairwise_relationship"
    if "ts_delta" in op_set:
        return "momentum_delta"
    if "ts_rank" in op_set:
        return "time_series_rank"
    if {"ts_zscore", "zscore"} & op_set:
        return "normalization"
    if "ts_std_dev" in op_set:
        return "volatility"
    if {"ts_mean", "ts_min", "ts_max"} & op_set:
        return "level_smoothing"
    if "rank" in op_set:
        return "cross_sectional_rank"
    return operators[0]


def parse_expression(expression: str) -> Dict[str, Any]:
    fields = extract_fields(expression)
    field_families = sorted({infer_field_family(field) for field in fields})
    operators = extract_operators(expression)
    return {
        "operators": operators,
        "fields": fields,
        "lookbacks": extract_lookbacks(expression),
        "first_ts_operator": next((op for op in operators if op.startswith("ts_")), None),
        "field_families": field_families,
        "primary_field_family": field_families[0] if field_families else "unknown",
        "template_family": infer_template_family(expression),
        "structure_family_key": compute_structure_family_key(expression),
    }


def bucket_lookback(value: int) -> str:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return "N"
    if number <= 0:
        return str(number)
    if number in COMMON_LOOKBACKS:
        return f"LB_{number}"
    if number < 5:
        return "LB_1_4"
    if number < 10:
        return "LB_5_9"
    if number < 20:
        return "LB_10_19"
    if number < 30:
        return "LB_20_29"
    if number < 60:
        return "LB_30_59"
    if number < 120:
        return "LB_60_119"
    if number < 252:
        return "LB_120_251"
    return "LB_252_PLUS"


def compute_structure_family_key(expression: str) -> str:
    if not isinstance(expression, str) or not expression.strip():
        return "UNKNOWN_EXPRESSION"

    fields = {field.lower(): infer_field_family(field) for field in extract_fields(expression)}
    parts: List[str] = []
    pos = 0
    token_pattern = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|-?\d+|\S")
    for match in token_pattern.finditer(expression.strip()):
        token = match.group(0)
        lower = token.lower()
        if re.fullmatch(r"-?\d+", token):
            value = int(token)
            parts.append(bucket_lookback(value) if value > 0 else token)
        elif re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", token):
            if lower in fields:
                parts.append(_family_token(fields[lower]))
            else:
                parts.append(lower)
        else:
            parts.append(token)
        pos = match.end()
    return _compact_expression_tokens(parts)


def quality_score(seed: Dict[str, Any]) -> float:
    score = _to_float(seed.get("sharpe")) or 0.0
    fitness = _to_float(seed.get("fitness"))
    returns = _to_float(seed.get("returns"))
    drawdown = _to_float(seed.get("drawdown"))
    expression = str(seed.get("expression") or seed.get("template") or "").strip()

    if fitness is not None and fitness > 0:
        score += min(fitness, 2.0) * 0.15
    if returns is not None and returns > 0:
        score += min(returns, 1.0) * 0.10
    if drawdown is not None and drawdown > 0:
        score -= min(drawdown, 2.0) * 0.10
    if not expression:
        score -= 0.25
    return round(score, 6)


def is_seed_candidate(
    row: Dict[str, Any],
    *,
    min_sharpe: float = 0.4,
    min_fitness: Optional[float] = 0.5,
) -> bool:
    sharpe = _to_float(row.get("sharpe"))
    fitness = _to_float(row.get("fitness"))
    quality_tag = str(row.get("quality_tag") or "").strip().lower()
    if sharpe is not None and sharpe >= min_sharpe:
        return True
    if min_fitness is not None and fitness is not None and fitness >= min_fitness:
        return True
    return quality_tag in QUALITY_TAGS


def make_seed_record(row: Dict[str, Any]) -> Dict[str, Any]:
    expression = _first_present(row, ("expression", "alpha_expression", "template"))
    parsed = parse_expression(expression)
    seed = {
        "source_row_id": row.get("id"),
        "alpha_id": _to_str(row.get("alpha_id")),
        "template": _to_str(row.get("template")),
        "expression": expression,
        "region": _to_str(row.get("region")),
        "sharpe": _to_float(row.get("sharpe")),
        "fitness": _to_float(row.get("fitness")),
        "returns": _to_float(row.get("returns")),
        "turnover": _to_float(row.get("turnover")),
        "drawdown": _to_float(row.get("drawdown")),
        "margin": _to_float(row.get("margin")),
        "long_count": _to_float(row.get("long_count")),
        "short_count": _to_float(row.get("short_count")),
        "operators": parsed["operators"],
        "fields": parsed["fields"],
        "lookbacks": parsed["lookbacks"],
        "field_families": parsed["field_families"],
        "primary_field_family": parsed["primary_field_family"],
        "template_family": parsed["template_family"],
        "structure_family_key": parsed["structure_family_key"],
        "created_at": _to_str(row.get("created_at") or row.get("timestamp")),
    }
    seed["quality_score"] = quality_score(seed)
    return seed


def deduplicate_seed_records(seed_records: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int]:
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for record in seed_records:
        grouped[str(record.get("structure_family_key") or "UNKNOWN_EXPRESSION")].append(record)

    kept_records: List[Dict[str, Any]] = []
    family_records: List[Dict[str, Any]] = []
    duplicates_skipped = 0
    for family_key, records in sorted(grouped.items()):
        kept = max(records, key=_seed_rank)
        duplicates_skipped += max(0, len(records) - 1)
        kept_records.append(kept)
        family_records.append(make_family_record(family_key, records, kept))

    kept_records.sort(key=_seed_rank, reverse=True)
    family_records.sort(key=lambda record: (record["best_sharpe"] is None, -(record["best_sharpe"] or 0), record["structure_family_key"]))
    return kept_records, family_records, duplicates_skipped


def make_family_record(family_key: str, records: Sequence[Dict[str, Any]], kept: Dict[str, Any]) -> Dict[str, Any]:
    sharpes = [record.get("sharpe") for record in records if record.get("sharpe") is not None]
    positive = [value for value in sharpes if value > 0]
    operators = sorted({op for record in records for op in record.get("operators", [])})
    lookbacks = sorted({lookback for record in records for lookback in record.get("lookbacks", [])})
    families = [record.get("primary_field_family") or "unknown" for record in records]
    primary = _most_common(families) or "unknown"
    avg_sharpe = sum(sharpes) / len(sharpes) if sharpes else None
    return {
        "structure_family_key": family_key,
        "count": len(records),
        "kept_seed_id": kept.get("alpha_id"),
        "kept_row_id": kept.get("source_row_id"),
        "avg_sharpe": avg_sharpe,
        "best_sharpe": max(sharpes) if sharpes else None,
        "worst_sharpe": min(sharpes) if sharpes else None,
        "positive_ratio": len(positive) / len(sharpes) if sharpes else None,
        "primary_field_family": primary,
        "operators": operators,
        "lookbacks": lookbacks,
        "recommendation": _family_recommendation(records, avg_sharpe),
    }


def _family_recommendation(records: Sequence[Dict[str, Any]], avg_sharpe: Optional[float]) -> str:
    if avg_sharpe is None:
        return "hold: missing Sharpe evidence"
    if avg_sharpe >= 0.7:
        return "promote: strong seed family"
    if avg_sharpe >= 0.4:
        return "keep: bootstrap elite candidate"
    if len(records) > 1 and avg_sharpe < 0:
        return "reduce: repeated weak family"
    return "monitor: limited evidence"


def _seed_rank(seed: Dict[str, Any]) -> Tuple[float, float, str]:
    score = _to_float(seed.get("quality_score"))
    sharpe = _to_float(seed.get("sharpe"))
    return (
        score if score is not None else float("-inf"),
        sharpe if sharpe is not None else float("-inf"),
        str(seed.get("alpha_id") or seed.get("source_row_id") or ""),
    )


def _family_token(family: str) -> str:
    label = str(family or "unknown").upper()
    label = label.replace("/", " ").replace("-", " ")
    label = re.sub(r"[^A-Z0-9]+", "_", label).strip("_")
    replacements = {
        "ANALYST_QUARTERLY_FORECAST": "ANALYST_QUARTERLY_FORECAST",
        "ANALYST_YEARLY_FORECAST": "ANALYST_YEARLY_FORECAST",
        "ACTUAL_VALUE_FUNDAMENTAL_ACTUAL": "ACTUAL_VALUE",
        "ANNUAL_FUNDAMENTAL": "ANNUAL_FUNDAMENTAL",
        "MODEL_QES_SCORE": "MODEL_QES",
        "RISK_CREDIT_SCORE": "RISK_CREDIT",
        "QUALITY_PROFITABILITY": "QUALITY_PROFITABILITY",
        "VALUE_VALUATION": "VALUE_VALUATION",
        "PRICE_VOLUME": "PRICE_VOLUME",
    }
    return f"{replacements.get(label, label or 'UNKNOWN')}_FIELD"


def _compact_expression_tokens(parts: Sequence[str]) -> str:
    text = "".join(parts)
    text = re.sub(r"\s+", "", text)
    return text


def _contains_any(text: str, keywords: Sequence[str]) -> bool:
    return any(keyword in text for keyword in keywords)


def _most_common(values: Iterable[str]) -> Optional[str]:
    counts: Dict[str, int] = defaultdict(int)
    for value in values:
        counts[value] += 1
    if not counts:
        return None
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]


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


def _to_str(value: Any) -> Optional[str]:
    if value in (None, ""):
        return None
    return str(value)


def safe_json_loads(value: Any) -> Dict[str, Any]:
    if not isinstance(value, str) or not value.strip():
        return {}
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}
