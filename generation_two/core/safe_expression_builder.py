"""
Safe semantic expression builder for economic alpha templates.

Builds concrete FASTEXPR expressions from safe numeric/economic fields before
the algorithmic generator falls back to random placeholder expressions.
"""

import random
import re
from typing import Dict, List, Optional


class SafeExpressionBuilder:
    """Create conservative economic FASTEXPR expressions from available fields."""

    SAFE_LOOKBACKS = (5, 10, 20, 60, 120, 252)

    ECONOMIC_KEYWORDS = {
        "roe",
        "roa",
        "roic",
        "margin",
        "cashflow",
        "cfo",
        "sales",
        "revenue",
        "eps",
        "estimate",
        "revision",
        "target",
        "growth",
        "debt",
        "leverage",
        "volatility",
        "beta",
        "turnover",
        "quality",
        "risk",
        "return",
        "returns",
        "price",
        "close",
    }

    UNSAFE_FIELD_TYPES = {"event", "events", "vector", "vectors"}

    UNSAFE_FIELD_KEYWORDS = {
        "event",
        "events",
        "vector",
        "vectors",
        "group",
        "reduce",
        "news",
        "headline",
        "body",
        "text",
        "word",
        "sentence",
        "description",
        "announcement",
        "timestamp",
        "record_end_time",
        "record_start_time",
        "arrival_time",
    }

    THEME_KEYWORDS = {
        "quality_level": ("quality", "roe", "roa", "roic", "margin"),
        "revision_momentum": ("revision", "estimate", "eps", "target"),
        "profitability_trend": ("roe", "roa", "roic", "margin", "eps", "cashflow", "cfo", "sales", "revenue", "growth"),
        "leverage_penalty": ("debt", "leverage", "risk"),
        "volatility_stability": ("volatility", "beta", "turnover", "risk"),
        "short_term_reversal": ("return", "returns", "price", "close"),
    }

    REQUIRED_OPERATORS = {
        "add",
        "subtract",
        "rank",
        "reverse",
        "ts_delta",
        "ts_mean",
        "ts_rank",
        "ts_std_dev",
    }

    def __init__(self, operators: List[Dict], data_fields: List[Dict]):
        self.operators = operators or []
        self.data_fields = data_fields or []
        self.available_operator_names = {
            str(op.get("name", "")).lower()
            for op in self.operators
            if isinstance(op, dict) and op.get("name")
        }

    def build(self) -> Optional[str]:
        """Return a safe semantic expression, or None if data/operators are insufficient."""
        if not self._has_required_operators():
            return None

        economic_fields = self._safe_economic_fields()
        if len(economic_fields) < 2:
            return None

        builders = [
            self._quality_level,
            self._revision_momentum,
            self._profitability_trend,
            self._leverage_penalty,
            self._volatility_stability,
            self._short_term_reversal,
        ]
        random.shuffle(builders)

        for builder in builders:
            expression = builder(economic_fields)
            if expression:
                return expression

        return None

    def _has_required_operators(self) -> bool:
        return self.REQUIRED_OPERATORS.issubset(self.available_operator_names)

    def _field_id(self, field: Dict) -> str:
        if not isinstance(field, dict):
            return str(field or "")
        return str(field.get("id") or field.get("field_id") or field.get("name") or "")

    def _field_text(self, field: Dict) -> str:
        if not isinstance(field, dict):
            return str(field or "").lower()

        parts = []
        for key in (
            "id",
            "field_id",
            "name",
            "description",
            "dataset",
            "datasetName",
            "category",
            "subcategory",
            "type",
            "fieldType",
            "dataType",
            "inputType",
            "outputType",
        ):
            value = field.get(key, "")
            if isinstance(value, dict):
                parts.extend(str(v) for v in value.values())
            else:
                parts.append(str(value))

        return " ".join(parts).lower()

    def _is_safe_field(self, field: Dict) -> bool:
        field_id = self._field_id(field).strip()
        if not field_id or not re.match(r"^[A-Za-z][A-Za-z0-9_]*$", field_id):
            return False

        type_values = []
        if isinstance(field, dict):
            for key in ("type", "fieldType", "dataType", "inputType", "outputType"):
                value = field.get(key, "")
                if isinstance(value, dict):
                    type_values.extend(str(v).lower() for v in value.values())
                else:
                    type_values.append(str(value).lower())

        if any(value in self.UNSAFE_FIELD_TYPES for value in type_values):
            return False

        text = self._field_text(field)
        return not any(keyword in text for keyword in self.UNSAFE_FIELD_KEYWORDS)

    def _safe_economic_fields(self) -> List[Dict]:
        fields = [
            field for field in self.data_fields
            if self._is_safe_field(field)
            and any(keyword in self._field_text(field) for keyword in self.ECONOMIC_KEYWORDS)
        ]
        random.shuffle(fields)
        return fields

    def _pick_field(self, fields: List[Dict], theme: str, fallback: bool = True) -> Optional[str]:
        keywords = self.THEME_KEYWORDS.get(theme, ())
        matches = [
            field for field in fields
            if any(keyword in self._field_text(field) for keyword in keywords)
        ]
        pool = matches if matches else (fields if fallback else [])
        if not pool:
            return None
        return self._field_id(random.choice(pool))

    def _lookback(self, short_only: bool = False) -> int:
        choices = (5, 10, 20) if short_only else self.SAFE_LOOKBACKS
        return random.choice(choices)

    def _quality_level(self, fields: List[Dict]) -> Optional[str]:
        field = self._pick_field(fields, "quality_level", fallback=False)
        if not field:
            return None
        return f"rank(ts_mean({field}, {self._lookback()}))"

    def _revision_momentum(self, fields: List[Dict]) -> Optional[str]:
        field = self._pick_field(fields, "revision_momentum", fallback=False)
        if not field:
            return None
        return f"rank(ts_delta({field}, {self._lookback(short_only=True)}))"

    def _profitability_trend(self, fields: List[Dict]) -> Optional[str]:
        field = self._pick_field(fields, "profitability_trend", fallback=False)
        if not field:
            return None
        return f"rank(ts_delta(ts_mean({field}, 20), {self._lookback()}))"

    def _leverage_penalty(self, fields: List[Dict]) -> Optional[str]:
        leverage = self._pick_field(fields, "leverage_penalty", fallback=False)
        quality = self._pick_field(fields, "quality_level")
        if not leverage or not quality:
            return None
        return f"subtract(rank(ts_mean({quality}, 60)), rank(ts_mean({leverage}, 60)))"

    def _volatility_stability(self, fields: List[Dict]) -> Optional[str]:
        field = self._pick_field(fields, "volatility_stability", fallback=False)
        if not field:
            return None
        lookback = self._lookback()
        return f"reverse(rank(ts_std_dev({field}, {lookback})))"

    def _short_term_reversal(self, fields: List[Dict]) -> Optional[str]:
        field = self._pick_field(fields, "short_term_reversal", fallback=False)
        if not field:
            return None
        return f"reverse(rank(ts_delta({field}, {self._lookback(short_only=True)})))"
