"""Feature-flagged result-aware helpers for controlled Phase C generation."""

from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


ALLOWED_PHASE_C_TS_OPERATORS = {
    "ts_mean",
    "ts_delta",
    "ts_rank",
    "ts_std_dev",
    "ts_zscore",
    "ts_min",
    "ts_max",
    "ts_corr",
    "ts_covariance",
    "ts_regression",
}

MUTABLE_UNARY_OPERATORS = {
    "ts_mean",
    "ts_delta",
    "ts_rank",
    "ts_zscore",
    "ts_std_dev",
}

BINARY_OPERATORS = {"ts_corr", "ts_covariance", "ts_regression"}
PHASE_C_LIGHT_OPERATORS = (
    "ts_mean",
    "ts_delta",
    "ts_rank",
    "ts_std_dev",
    "ts_zscore",
    "ts_min",
    "ts_max",
)
PHASE_C_HEAVY_OPERATORS = ("ts_corr", "ts_covariance", "ts_regression")
VALID_LOOKBACKS = (5, 10, 20, 30, 60)
WEIGHT_MIN = 0.25
WEIGHT_MAX = 5.0

DEFAULT_PHASE_C_LANE_SHARES = {
    "light": 0.70,
    "heavy": 0.20,
    "random": 0.10,
}
DEFAULT_PHASE_C_HEAVY_INTERNAL_SHARES = {
    "ts_corr": 0.45,
    "ts_covariance": 0.30,
    "ts_regression": 0.25,
}


def is_result_aware_generation_enabled() -> bool:
    return os.getenv("WQ_RESULT_AWARE_GENERATION", "").strip().lower() in {"1", "true", "yes", "y", "on"}


def default_memory_dir() -> Path:
    return Path(os.getenv("WQ_ALPHA_MEMORY_DIR", "generation_two/memory"))


class PhaseCOperatorBudgetAllocator:
    """Soft budget allocator for Phase C TS operator lanes."""

    def __init__(self):
        self.light_operators = set(PHASE_C_LIGHT_OPERATORS)
        self.heavy_operators = set(PHASE_C_HEAVY_OPERATORS)
        self.lane_shares, self.used_fallback = _load_lane_shares()
        self.heavy_internal_shares, heavy_internal_fallback = _load_heavy_internal_shares()
        self.used_fallback = self.used_fallback or heavy_internal_fallback
        self.lane_counts = Counter()
        self.operator_counts = Counter()
        self.total_selections = 0
        self._record_enabled()

    def choose_operator(
        self,
        available_operator_names: Iterable[str],
        *,
        operator_weights: Optional[Counter] = None,
        bad_operator_values: Optional[set] = None,
    ) -> Tuple[Optional[str], str]:
        available = {
            str(name).strip().lower()
            for name in available_operator_names
            if str(name).strip().lower() in ALLOWED_PHASE_C_TS_OPERATORS
        }
        if not available:
            self._record_fallback()
            return None, "none"

        light_available = sorted(available & self.light_operators)
        lanes = {
            "light": light_available,
            "heavy": sorted(available & self.heavy_operators),
            # Random lane is intentionally light-first.  If it uses the full
            # operator pool while a light pool exists, result-aware memory can
            # accidentally push heavy operators one selection beyond the heavy
            # budget cap.  Only fall back to all operators when no light
            # operator is available.
            "random": light_available or sorted(available),
        }
        lanes = {lane: operators for lane, operators in lanes.items() if operators and self.lane_shares.get(lane, 0.0) > 0}
        if not lanes:
            self._record_fallback()
            return None, "none"

        lane = self._choose_lane(lanes)
        operators = lanes[lane]
        operator = self._choose_operator_inside_lane(
            lane,
            operators,
            operator_weights=operator_weights,
            bad_operator_values=bad_operator_values,
        )
        self._record_selection(lane, operator)
        return operator, lane

    def _choose_lane(self, lanes: Dict[str, List[str]]) -> str:
        projected_total = self.total_selections + 1
        return max(
            lanes,
            key=lambda lane: (
                self.lane_shares.get(lane, 0.0) * projected_total - self.lane_counts[lane],
                self.lane_shares.get(lane, 0.0),
                {"light": 2, "heavy": 1, "random": 0}.get(lane, 0),
            ),
        )

    def _choose_operator_inside_lane(
        self,
        lane: str,
        operators: List[str],
        *,
        operator_weights: Optional[Counter],
        bad_operator_values: Optional[set],
    ) -> str:
        bad_operator_values = bad_operator_values or set()
        weights = operator_weights or Counter()

        if lane == "heavy":
            return max(
                operators,
                key=lambda operator: (
                    self.heavy_internal_shares.get(operator, 0.0) * (self.lane_counts["heavy"] + 1)
                    - self.operator_counts[operator],
                    _clamped(weights.get(operator, 0.0)) * (0.25 if operator in bad_operator_values else 1.0),
                    operator,
                ),
            )

        if lane == "random":
            return min(operators, key=lambda operator: (self.operator_counts[operator], operator))

        return max(
            operators,
            key=lambda operator: (
                -self.operator_counts[operator],
                _clamped(weights.get(operator, 0.0)) * (0.25 if operator in bad_operator_values else 1.0),
                -PHASE_C_LIGHT_OPERATORS.index(operator) if operator in PHASE_C_LIGHT_OPERATORS else 0,
            ),
        )

    def _record_enabled(self):
        _increment_stat("phase_c_budget_allocator_enabled")
        if self.used_fallback:
            _increment_stat("phase_c_operator_budget_fallback")
        if self.lane_shares.get("heavy", 0.0) > 0:
            _increment_stat("phase_c_heavy_budget_preserved")

    def _record_fallback(self):
        _increment_stat("phase_c_operator_budget_fallback")

    def _record_selection(self, lane: str, operator: str):
        self.total_selections += 1
        self.lane_counts[lane] += 1
        self.operator_counts[operator] += 1
        _increment_stat(f"phase_c_lane_{lane}_selected")
        _increment_lane_distribution(lane, operator)


def _load_lane_shares() -> Tuple[Dict[str, float], bool]:
    names = {
        "light": "WQ_PHASE_C_LIGHT_SHARE",
        "heavy": "WQ_PHASE_C_HEAVY_SHARE",
        "random": "WQ_PHASE_C_RANDOM_SHARE",
    }
    shares = {}
    used_fallback = False
    for lane, env_name in names.items():
        value, valid = _read_nonnegative_float_env(env_name, DEFAULT_PHASE_C_LANE_SHARES[lane])
        if not valid:
            return dict(DEFAULT_PHASE_C_LANE_SHARES), True
        shares[lane] = value

    total = sum(shares.values())
    if total <= 0:
        return dict(DEFAULT_PHASE_C_LANE_SHARES), True
    shares = {lane: value / total for lane, value in shares.items()}

    heavy_min, min_valid = _read_nonnegative_float_env("WQ_PHASE_C_HEAVY_MIN_SHARE", 0.10)
    heavy_max, max_valid = _read_nonnegative_float_env("WQ_PHASE_C_HEAVY_MAX_SHARE", 0.35)
    if not min_valid or not max_valid or heavy_max < heavy_min:
        heavy_min, heavy_max = 0.10, 0.35
        used_fallback = True

    explicit_heavy_zero = os.getenv("WQ_PHASE_C_HEAVY_SHARE") is not None and shares["heavy"] == 0
    if shares["heavy"] > heavy_max:
        shares = _redistribute_heavy(shares, heavy_max)
        _increment_stat("phase_c_heavy_budget_capped")
    elif shares["heavy"] > 0 and shares["heavy"] < heavy_min and not explicit_heavy_zero:
        shares = _redistribute_heavy(shares, heavy_min)
        _increment_stat("phase_c_heavy_budget_preserved")

    return shares, used_fallback


def _load_heavy_internal_shares() -> Tuple[Dict[str, float], bool]:
    names = {
        "ts_corr": "WQ_PHASE_C_TS_CORR_SHARE",
        "ts_covariance": "WQ_PHASE_C_TS_COVARIANCE_SHARE",
        "ts_regression": "WQ_PHASE_C_TS_REGRESSION_SHARE",
    }
    shares = {}
    for operator, env_name in names.items():
        value, valid = _read_nonnegative_float_env(env_name, DEFAULT_PHASE_C_HEAVY_INTERNAL_SHARES[operator])
        if not valid:
            return dict(DEFAULT_PHASE_C_HEAVY_INTERNAL_SHARES), True
        shares[operator] = value
    total = sum(shares.values())
    if total <= 0:
        return dict(DEFAULT_PHASE_C_HEAVY_INTERNAL_SHARES), True
    return {operator: value / total for operator, value in shares.items()}, False


def _read_nonnegative_float_env(name: str, default: float) -> Tuple[float, bool]:
    raw = os.getenv(name)
    if raw is None or str(raw).strip() == "":
        return default, True
    try:
        value = float(str(raw).strip())
    except ValueError:
        return default, False
    if value < 0:
        return default, False
    return value, True


def _redistribute_heavy(shares: Dict[str, float], heavy_share: float) -> Dict[str, float]:
    other_total = shares.get("light", 0.0) + shares.get("random", 0.0)
    remaining = max(0.0, 1.0 - heavy_share)
    if other_total <= 0:
        return {"light": remaining, "heavy": heavy_share, "random": 0.0}
    return {
        "light": remaining * shares.get("light", 0.0) / other_total,
        "heavy": heavy_share,
        "random": remaining * shares.get("random", 0.0) / other_total,
    }


class ResultAwarePhaseCAdvisor:
    """Loads sidecar memory and proposes safe Phase C TS expressions."""

    def __init__(self, memory_dir: Path | str = None):
        self.memory_dir = Path(memory_dir) if memory_dir is not None else default_memory_dir()
        self.memory_path = Path(os.getenv("WQ_ALPHA_MEMORY_BANK_PATH", str(self.memory_dir / "alpha_memory_bank.jsonl")))
        self.bad_patterns_path = Path(os.getenv("WQ_BAD_PATTERNS_PATH", str(self.memory_dir / "bad_patterns.jsonl")))
        self.records = []
        self.bad_patterns = []
        self.operator_weights = Counter()
        self.field_weights = Counter()
        self.field_family_weights = Counter()
        self.lookback_weights = Counter()
        self.template_family_weights = Counter()
        self.bad_operator_values = set()
        self.bad_field_values = set()
        self.bad_field_family_values = set()
        self.bad_lookback_values = set()
        self.bad_template_family_values = set()
        self.reverse_candidates = []
        self.loaded = False

    def load(self):
        if self.loaded:
            return self
        self.loaded = True
        _record_stat("result_aware_enabled")
        self.records = _read_jsonl(self.memory_path)
        self.bad_patterns = _read_jsonl(self.bad_patterns_path)
        _record_stat("result_aware_memory_loaded")
        if self.records:
            _record_stat("result_aware_memory_records", len(self.records))
        if self.bad_patterns:
            _record_stat("result_aware_bad_patterns_loaded", len(self.bad_patterns))
        self._compute_weights()
        return self

    def has_useful_memory(self) -> bool:
        return bool(
            self.operator_weights
            or self.field_weights
            or self.lookback_weights
            or self.template_family_weights
        )

    def propose_expression(
        self,
        *,
        available_operator_names: Iterable[str],
        fields: List[Dict],
        generated_expressions: set,
        preferred_operator: str = None,
    ) -> Optional[Tuple[str, str, int, List[str]]]:
        self.load()
        if not self.has_useful_memory():
            _record_stat("result_aware_fallback_to_deterministic")
            return None

        available = {
            str(name).strip().lower()
            for name in available_operator_names
            if str(name).strip().lower() in ALLOWED_PHASE_C_TS_OPERATORS
        }
        numeric_fields = [field for field in fields or [] if _field_id(field)]
        if not available or not numeric_fields:
            _record_stat("result_aware_fallback_to_deterministic")
            return None

        if preferred_operator:
            preferred_operator = str(preferred_operator).strip().lower()
            operators = [preferred_operator] if preferred_operator in available else []
        else:
            operators = self._ranked_operators(available)

        for operator in operators:
            if operator in self.bad_operator_values and len(available) > 1:
                _record_stat("result_aware_bad_pattern_skipped")
                continue
            family = self._family_for_operator(operator)
            lookbacks = self._ranked_lookbacks()
            if operator in BINARY_OPERATORS:
                expression_info = self._build_pairwise_expression(
                    operator,
                    family,
                    numeric_fields,
                    lookbacks,
                    generated_expressions,
                )
            else:
                expression_info = self._build_unary_expression(
                    operator,
                    family,
                    numeric_fields,
                    lookbacks,
                    generated_expressions,
                )
            if expression_info:
                return expression_info

        _record_stat("result_aware_fallback_to_deterministic")
        return None

    def _compute_weights(self):
        for record in self.records:
            if not isinstance(record, dict):
                continue
            metrics = record.get("metrics") if isinstance(record.get("metrics"), dict) else {}
            sharpe = _to_float(metrics.get("sharpe"))
            labels = record.get("labels") if isinstance(record.get("labels"), dict) else {}
            features = record.get("features") if isinstance(record.get("features"), dict) else {}
            quality_tag = str(labels.get("quality_tag") or "").lower()
            if labels.get("reverse_candidate") or quality_tag == "reverse_candidate":
                self.reverse_candidates.append(record)
                _record_stat("result_aware_reverse_candidate_seen")

            delta = _signal_weight(sharpe, quality_tag)
            if delta == 0:
                continue
            for operator in features.get("operators") or []:
                operator = str(operator).lower()
                if operator in ALLOWED_PHASE_C_TS_OPERATORS:
                    self.operator_weights[operator] += delta
            for field in features.get("fields") or []:
                field_id = str(field).strip()
                if field_id:
                    self.field_weights[field_id] += delta
            for family in features.get("field_families") or []:
                family = str(family).strip().lower()
                if family:
                    self.field_family_weights[family] += delta
            for lookback in features.get("lookbacks") or []:
                if _to_int(lookback) in VALID_LOOKBACKS:
                    self.lookback_weights[str(_to_int(lookback))] += delta
            template_family = str(features.get("template_family") or "").strip().lower()
            if template_family:
                self.template_family_weights[template_family] += delta

        for pattern in self.bad_patterns:
            if not isinstance(pattern, dict):
                continue
            scope = str(pattern.get("pattern_scope") or "").strip().lower()
            value = str(pattern.get("pattern_value") or "").strip()
            avg_sharpe = _to_float(pattern.get("avg_sharpe"))
            if not value or avg_sharpe is None or avg_sharpe >= 0:
                continue
            penalty = max(0.5, min(2.0, abs(avg_sharpe)))
            if scope == "operator":
                self.bad_operator_values.add(value.lower())
                self.operator_weights[value.lower()] -= penalty
            elif scope == "field":
                self.bad_field_values.add(value)
                self.field_weights[value] -= penalty
            elif scope == "field_family":
                self.bad_field_family_values.add(value.lower())
                self.field_family_weights[value.lower()] -= penalty
            elif scope == "lookback":
                self.bad_lookback_values.add(value)
                self.lookback_weights[value] -= penalty
            elif scope == "template_family":
                self.bad_template_family_values.add(value.lower())
                self.template_family_weights[value.lower()] -= penalty

    def _ranked_operators(self, available: set) -> List[str]:
        ranked = sorted(
            available,
            key=lambda name: (-_clamped(self.operator_weights.get(name, 0.0)), name),
        )
        if ranked and self.operator_weights.get(ranked[0], 0) > 0:
            _record_stat("result_aware_operator_boost_used")
        return ranked

    def _ranked_lookbacks(self) -> List[int]:
        ranked = sorted(
            VALID_LOOKBACKS,
            key=lambda value: (-_clamped(self.lookback_weights.get(str(value), 0.0)), value),
        )
        if ranked and self.lookback_weights.get(str(ranked[0]), 0) > 0:
            _record_stat("result_aware_lookback_boost_used")
        return ranked

    def _ranked_fields(self, fields: List[Dict]) -> List[Dict]:
        ranked = sorted(
            fields,
            key=lambda field: (
                -_clamped(
                    self.field_weights.get(_field_id(field), 0.0)
                    + self.field_family_weights.get(_infer_field_family(_field_id(field)), 0.0)
                ),
                _field_id(field),
            ),
        )
        if ranked and (
            self.field_weights.get(_field_id(ranked[0]), 0) > 0
            or self.field_family_weights.get(_infer_field_family(_field_id(ranked[0])), 0) > 0
        ):
            _record_stat("result_aware_field_boost_used")
        return ranked

    def _build_unary_expression(self, operator, family, fields, lookbacks, generated_expressions):
        for field in self._ranked_fields(fields):
            field_id = _field_id(field)
            if field_id in self.bad_field_values and len(fields) > 1:
                _record_stat("result_aware_bad_pattern_skipped")
                continue
            if _infer_field_family(field_id) in self.bad_field_family_values and len(fields) > 1:
                _record_stat("result_aware_bad_pattern_skipped")
                continue
            for lookback in lookbacks:
                if str(lookback) in self.bad_lookback_values and len(lookbacks) > 1:
                    _record_stat("result_aware_bad_pattern_skipped")
                    continue
                expression = f"{operator}({field_id}, {lookback})"
                if expression not in generated_expressions:
                    return expression, family, lookback, [field_id]
                _record_stat("result_aware_duplicate_skipped")
        return None

    def _build_pairwise_expression(self, operator, family, fields, lookbacks, generated_expressions):
        ranked_fields = self._ranked_fields(fields)
        for first in ranked_fields:
            first_id = _field_id(first)
            for second in ranked_fields:
                second_id = _field_id(second)
                if first_id == second_id:
                    continue
                if _field_type(first) != _field_type(second):
                    continue
                for lookback in lookbacks:
                    expression = f"{operator}({first_id}, {second_id}, {lookback})"
                    if expression not in generated_expressions:
                        return expression, family, lookback, [first_id, second_id]
                    _record_stat("result_aware_duplicate_skipped")
        return None

    def _family_for_operator(self, operator: str) -> str:
        if operator in BINARY_OPERATORS:
            return "pairwise_relationship"
        if operator == "ts_delta":
            return "momentum_revision"
        if operator in {"ts_std_dev"}:
            return "stability_volatility"
        if operator in {"ts_min", "ts_max"}:
            return "fundamental_trend_quality"
        if operator in {"ts_mean", "ts_zscore"}:
            return "model_prediction_stability"
        weighted_family = _best_counter_key(self.template_family_weights)
        mapped = {
            "pairwise_relationship": "pairwise_relationship",
            "momentum_delta": "momentum_revision",
            "time_series_rank": "level_normalization",
            "normalization": "level_normalization",
            "volatility": "stability_volatility",
            "level_smoothing": "model_prediction_stability",
        }.get(weighted_family)
        if mapped:
            return mapped
        return "level_normalization"


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    records = []
    try:
        if not path.exists():
            return records
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(record, dict):
                    records.append(record)
    except OSError:
        return []
    return records


def _signal_weight(sharpe: Optional[float], quality_tag: str) -> float:
    if sharpe is None:
        return 0.0
    if sharpe <= -0.5 or quality_tag == "reverse_candidate":
        return 0.0
    weight = max(-1.0, min(2.0, sharpe))
    if quality_tag == "elite":
        weight += 1.0
    elif quality_tag == "promising":
        weight += 0.5
    elif quality_tag == "weak":
        weight -= 0.25
    return weight


def _clamped(value: float) -> float:
    return max(WEIGHT_MIN, min(WEIGHT_MAX, 1.0 + float(value or 0.0)))


def _field_id(field: Dict) -> str:
    if not isinstance(field, dict):
        return str(field or "").strip()
    return str(field.get("id") or field.get("field_id") or field.get("name") or "").strip()


def _field_type(field: Dict) -> str:
    if not isinstance(field, dict):
        return ""
    for key in ("type", "fieldType", "dataType", "inputType", "outputType"):
        value = field.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip().lower()
    return ""


def _infer_field_family(field_id: str) -> str:
    text = str(field_id or "").lower()
    if any(token in text for token in ("sales", "revenue", "income", "margin", "profit")):
        return "fundamental_income"
    if any(token in text for token in ("asset", "cash", "debt", "book", "equity")):
        return "fundamental_balance"
    if any(token in text for token in ("return", "price", "volume", "turnover")):
        return "price_volume"
    if any(token in text for token in ("model", "score", "forecast", "prediction")):
        return "model"
    if any(token in text for token in ("eps", "estimate", "revision", "analyst")):
        return "analyst_estimate"
    return "other"


def _to_float(value: Any) -> Optional[float]:
    try:
        if value in (None, ""):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_int(value: Any) -> Optional[int]:
    try:
        if value in (None, ""):
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def _best_counter_key(counter: Counter) -> str:
    if not counter:
        return ""
    return max(counter.items(), key=lambda item: (item[1], item[0]))[0]


def _record_stat(reason: str, amount: int = 1):
    try:
        from .runtime_generation_stats import get_runtime_generation_stats

        get_runtime_generation_stats().record_rejection(reason, amount)
    except Exception:
        return


def _increment_stat(name: str, amount: int = 1):
    try:
        from .runtime_generation_stats import get_runtime_generation_stats

        get_runtime_generation_stats().increment(name, amount)
    except Exception:
        return


def _increment_lane_distribution(lane: str, operator: str):
    try:
        from .runtime_generation_stats import get_runtime_generation_stats

        stats = get_runtime_generation_stats()
        with stats._lock:
            stats.phase_c_operator_lane_distribution[f"{lane}:{operator}"] += 1
    except Exception:
        return
