"""Sidecar economic alpha hypothesis library.

This module is intentionally standalone. It classifies caller-supplied field
names into coarse economic families and exposes conservative compatibility
helpers for future generation components.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


HEAVY_OPERATORS = {"ts_corr", "ts_covariance", "ts_regression"}
PHASE_C_TS_OPERATORS = {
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


@dataclass(frozen=True)
class EconomicAlphaFamily:
    """Economic hypothesis metadata for one field/operator family."""

    name: str
    hypothesis: str
    field_keywords: Sequence[str]
    preferred_operators: Sequence[str]
    allowed_lookbacks: Sequence[int]
    default_direction: str
    avoid_rules: Sequence[str]
    heavy_operator_policy: str


@dataclass(frozen=True)
class EconomicQualityScore:
    """Deterministic sidecar score for one economic alpha candidate."""

    total_score: float
    components: Dict[str, float]
    family: str
    field: str
    operator: str
    lookback: Optional[int]
    expression: str
    candidate_fields: Tuple[str, ...]
    memory_records_used: int
    bad_patterns_used: int


ECONOMIC_ALPHA_FAMILIES: Dict[str, EconomicAlphaFamily] = {
    "analyst_revision_momentum": EconomicAlphaFamily(
        name="analyst_revision_momentum",
        hypothesis="Analyst estimate revisions and forecast changes can persist over short to medium horizons.",
        field_keywords=("smart_ests", "estimate", "estimates", "consensus", "forecast", "revision", "revisions"),
        preferred_operators=("ts_delta", "ts_rank", "ts_zscore", "ts_mean"),
        allowed_lookbacks=(5, 10, 20, 30, 60),
        default_direction="positive",
        avoid_rules=("avoid event-input fields", "avoid unreplaced placeholders"),
        heavy_operator_policy="avoid by default; use only with explicit Phase C heavy budget",
    ),
    "earnings_surprise_momentum": EconomicAlphaFamily(
        name="earnings_surprise_momentum",
        hypothesis="Earnings surprises can produce delayed price discovery and post-announcement drift.",
        field_keywords=("pred_surps", "surprise", "surprises", "earnings", "eps", "announcement"),
        preferred_operators=("ts_rank", "ts_delta", "ts_zscore", "ts_mean"),
        allowed_lookbacks=(5, 10, 20, 30, 60),
        default_direction="positive",
        avoid_rules=("avoid event-input fields", "avoid stale one-off announcement fields"),
        heavy_operator_policy="avoid by default; pairwise forms require explicit heavy budget",
    ),
    "quality_profitability": EconomicAlphaFamily(
        name="quality_profitability",
        hypothesis="High quality and profitable firms may earn persistent risk-adjusted premia.",
        field_keywords=("roe", "roa", "margin", "margins", "cashflow", "cash_flow", "ebit", "ebitda", "quality", "profit"),
        preferred_operators=("ts_rank", "ts_mean", "ts_zscore", "ts_std_dev"),
        allowed_lookbacks=(20, 30, 60),
        default_direction="positive",
        avoid_rules=("avoid leverage-only fields unless classified as stability",),
        heavy_operator_policy="avoid by default; heavy operators rarely needed for single-name quality",
    ),
    "value_reversal": EconomicAlphaFamily(
        name="value_reversal",
        hypothesis="Cheap valuation signals may revert as prices converge toward fundamentals.",
        field_keywords=("book", "bvps", "value", "valuation", "yield", "dividend", "earnings_yield"),
        preferred_operators=("ts_rank", "ts_zscore", "ts_mean", "ts_delta"),
        allowed_lookbacks=(20, 30, 60),
        default_direction="positive",
        avoid_rules=("avoid mixing value fields with short lookbacks only",),
        heavy_operator_policy="avoid by default; pairwise valuation relationships require explicit heavy budget",
    ),
    "low_volatility_stability": EconomicAlphaFamily(
        name="low_volatility_stability",
        hypothesis="Lower volatility and more stable firms can outperform after risk adjustment.",
        field_keywords=("volatility", "risk", "uncertainty", "beta", "leverage", "stability", "stable"),
        preferred_operators=("ts_std_dev", "ts_rank", "ts_zscore", "ts_mean", "ts_min", "ts_max", "ts_corr"),
        allowed_lookbacks=(20, 30, 60),
        default_direction="negative",
        avoid_rules=("avoid treating risk level as momentum without explicit direction",),
        heavy_operator_policy="avoid by default; correlation-heavy variants need explicit heavy budget",
    ),
    "sentiment_innovation_score": EconomicAlphaFamily(
        name="sentiment_innovation_score",
        hypothesis="Sentiment, model scores, and innovation proxies can capture changing expectations.",
        field_keywords=("sentiment", "score", "innovation", "qes", "sinc", "model"),
        preferred_operators=("ts_delta", "ts_rank", "ts_zscore", "ts_mean"),
        allowed_lookbacks=(5, 10, 20, 30),
        default_direction="positive",
        avoid_rules=("avoid opaque event-only inputs", "avoid unvalidated guessed operators"),
        heavy_operator_policy="avoid by default; heavy exploration only through explicit budget",
    ),
    "short_term_reversal": EconomicAlphaFamily(
        name="short_term_reversal",
        hypothesis="Very recent price or volume moves can mean-revert over short horizons.",
        field_keywords=("return", "returns", "close", "open", "vwap", "volume", "turnover"),
        preferred_operators=("ts_delta", "ts_rank", "ts_zscore", "ts_mean"),
        allowed_lookbacks=(5, 10, 20),
        default_direction="negative",
        avoid_rules=("avoid long lookbacks for explicitly short-term reversal",),
        heavy_operator_policy="avoid by default; keep fast unless explicit heavy budget is available",
    ),
    "medium_term_momentum": EconomicAlphaFamily(
        name="medium_term_momentum",
        hypothesis="Medium-horizon trends can persist as information diffuses gradually.",
        field_keywords=("momentum", "trend", "return_60", "return_120", "ret_60", "ret_120", "price_momentum"),
        preferred_operators=("ts_rank", "ts_delta", "ts_mean", "ts_zscore"),
        allowed_lookbacks=(20, 30, 60),
        default_direction="positive",
        avoid_rules=("avoid confusing one-day reversal fields with medium-term momentum",),
        heavy_operator_policy="avoid by default; pairwise momentum variants require explicit heavy budget",
    ),
}


def is_economic_alpha_library_enabled() -> bool:
    """Return True only for the explicit Phase C integration flag."""
    return os.getenv("WQ_ECONOMIC_ALPHA_LIBRARY", "0").strip() == "1"


def parse_economic_share(name: str, default: float, *, minimum: float = 0.0, maximum: float = 1.0) -> float:
    """Parse bounded economic integration shares with conservative fallbacks."""
    try:
        value = float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default
    if value < minimum or value > maximum:
        return default
    return value


def parse_economic_family_explore_share() -> float:
    return parse_economic_share("WQ_ECON_FAMILY_EXPLORE_SHARE", 0.20)


def parse_economic_top_field_share() -> float:
    return parse_economic_share("WQ_ECON_TOP_FIELD_SHARE", 0.70)


def parse_economic_heavy_share_cap() -> float:
    return parse_economic_share("WQ_ECON_HEAVY_SHARE_CAP", 0.05)


def is_alpha_quality_gate_enabled() -> bool:
    """Return True only for the explicit economic quality gate flag."""
    return os.getenv("WQ_ALPHA_QUALITY_GATE", "0").strip() == "1"


def parse_alpha_min_quality_score() -> float:
    return parse_economic_share("WQ_ALPHA_MIN_QUALITY_SCORE", 0.0)


def parse_alpha_top_field_share() -> float:
    return parse_economic_share("WQ_ALPHA_TOP_FIELD_SHARE", 0.70)


def parse_alpha_explore_share() -> float:
    return parse_economic_share("WQ_ALPHA_EXPLORE_SHARE", 0.30)


def parse_alpha_heavy_min_score() -> float:
    return parse_economic_share("WQ_ALPHA_HEAVY_MIN_SCORE", 0.75)


def get_all_families() -> Dict[str, EconomicAlphaFamily]:
    """Return a shallow copy of the family registry."""
    return dict(ECONOMIC_ALPHA_FAMILIES)


def classify_fields(available_fields: Iterable[object]) -> Dict[str, List[str]]:
    """Classify supplied fields into economic families without inventing fields."""
    classified: Dict[str, List[str]] = {name: [] for name in ECONOMIC_ALPHA_FAMILIES}
    for raw_field in available_fields or []:
        field = _extract_field_name(raw_field)
        if not field:
            continue
        family = get_family_for_field(field)
        if family:
            classified[family].append(field)
    return {family: fields for family, fields in classified.items() if fields}


def get_family_for_field(field: object) -> Optional[str]:
    """Return the best economic family for one field name, or None."""
    field_name = _extract_field_name(field)
    if not field_name:
        return None
    normalized = _normalize(field_name)
    for family_name, family in ECONOMIC_ALPHA_FAMILIES.items():
        if any(_normalize(keyword) in normalized for keyword in family.field_keywords):
            return family_name
    return None


def get_preferred_operators(family: Optional[str]) -> List[str]:
    """Return preferred operators for a known family, else an empty list."""
    family_info = ECONOMIC_ALPHA_FAMILIES.get(str(family or ""))
    return list(family_info.preferred_operators) if family_info else []


def get_allowed_lookbacks(family: Optional[str]) -> List[int]:
    """Return allowed lookbacks for a known family, else an empty list."""
    family_info = ECONOMIC_ALPHA_FAMILIES.get(str(family or ""))
    return list(family_info.allowed_lookbacks) if family_info else []


def is_operator_compatible(family: Optional[str], operator: Optional[str]) -> bool:
    """Check whether an operator is preferred for a family and Phase C-safe."""
    op = str(operator or "").strip().lower()
    if op not in PHASE_C_TS_OPERATORS:
        return False
    return op in get_preferred_operators(family)


def is_heavy_operator(operator: Optional[str]) -> bool:
    """Return True for explicitly heavy Phase C time-series operators."""
    return str(operator or "").strip().lower() in HEAVY_OPERATORS


def is_lookback_allowed(family: Optional[str], lookback: object) -> bool:
    """Validate a lookback against family policy."""
    try:
        value = int(lookback)
    except (TypeError, ValueError):
        return False
    return value in get_allowed_lookbacks(family)


def load_economic_quality_memory(
    *,
    memory_dir: object = None,
    alpha_memory_path: object = None,
    bad_patterns_path: object = None,
) -> Tuple[List[Dict], List[Dict]]:
    """Load sidecar memory and bad-pattern JSONL files, skipping malformed rows."""
    if memory_dir is not None:
        base = Path(memory_dir)
        alpha_memory_path = alpha_memory_path or base / "alpha_memory_bank.jsonl"
        bad_patterns_path = bad_patterns_path or base / "bad_patterns.jsonl"

    records = _load_jsonl_records(alpha_memory_path, stat_loaded="alpha_quality_memory_loaded")
    bad_patterns = _load_jsonl_records(bad_patterns_path, stat_loaded=None)
    return records, bad_patterns


def score_economic_alpha_candidate(
    *,
    family: object = None,
    field: object = None,
    operator: object = None,
    lookback: object = None,
    expression: object = None,
    memory_records: Optional[Iterable[Dict]] = None,
    bad_patterns: Optional[Iterable[Dict]] = None,
    memory_dir: object = None,
    alpha_memory_path: object = None,
    bad_patterns_path: object = None,
) -> EconomicQualityScore:
    """Score an economic candidate without changing generation behavior."""
    candidate_family = str(family or "").strip()
    candidate_field = _extract_field_name(field)
    candidate_operator = str(operator or "").strip().lower()
    candidate_lookback = _safe_int(lookback)
    candidate_expression = str(expression or "").strip()

    if memory_records is None and bad_patterns is None and (
        memory_dir is not None or alpha_memory_path is not None or bad_patterns_path is not None
    ):
        loaded_records, loaded_bad_patterns = load_economic_quality_memory(
            memory_dir=memory_dir,
            alpha_memory_path=alpha_memory_path,
            bad_patterns_path=bad_patterns_path,
        )
        memory_records = loaded_records
        bad_patterns = loaded_bad_patterns
    else:
        memory_records = list(memory_records or [])
        bad_patterns = list(bad_patterns or [])

    memory_records = [_normalize_memory_record(record) for record in memory_records or [] if isinstance(record, dict)]
    memory_records = [record for record in memory_records if record]
    bad_patterns = [pattern for pattern in bad_patterns or [] if isinstance(pattern, dict)]

    components: Dict[str, float] = {
        "family_match": _family_match_score(candidate_family, candidate_field),
        "operator_compatibility": 0.18 if is_operator_compatible(candidate_family, candidate_operator) else -0.12,
        "lookback_compatibility": 0.14 if is_lookback_allowed(candidate_family, candidate_lookback) else -0.08,
        "field_historical": _historical_component(memory_records, field=candidate_field),
        "operator_historical": _historical_component(memory_records, operator=candidate_operator),
        "field_operator_pair": _historical_component(memory_records, field=candidate_field, operator=candidate_operator),
        "operator_lookback": _historical_component(memory_records, operator=candidate_operator, lookback=candidate_lookback),
        "bad_pattern_penalty": _bad_pattern_penalty(
            bad_patterns,
            family=candidate_family,
            field=candidate_field,
            operator=candidate_operator,
            lookback=candidate_lookback,
        ),
        "heavy_operator_penalty": _heavy_operator_penalty(memory_records, candidate_operator),
        "duplicate_penalty": _duplicate_penalty(memory_records, candidate_expression),
    }
    total = _clamp(0.50 + sum(components.values()), 0.0, 1.0)
    if components["bad_pattern_penalty"] < 0:
        _record_quality_counter("alpha_quality_bad_pattern_penalty")
    if components["heavy_operator_penalty"] < 0:
        _record_quality_counter("alpha_quality_heavy_penalty")
    _record_quality_counter("alpha_quality_score_computed")

    return EconomicQualityScore(
        total_score=round(total, 6),
        components={key: round(value, 6) for key, value in components.items()},
        family=candidate_family,
        field=candidate_field,
        operator=candidate_operator,
        lookback=candidate_lookback,
        expression=candidate_expression,
        candidate_fields=tuple(field for field in (candidate_field,) if field),
        memory_records_used=len(memory_records),
        bad_patterns_used=len(bad_patterns),
    )


def _extract_field_name(field: object) -> str:
    if isinstance(field, dict):
        for key in ("id", "name", "field", "field_id"):
            value = field.get(key)
            if value:
                return str(value).strip()
        return ""
    return str(field or "").strip()


def _normalize(text: str) -> str:
    return str(text or "").strip().lower()


def _load_jsonl_records(path: object, *, stat_loaded: Optional[str]) -> List[Dict]:
    if not path:
        _record_quality_counter("alpha_quality_memory_missing")
        return []
    file_path = Path(path)
    if not file_path.exists() or not file_path.is_file():
        _record_quality_counter("alpha_quality_memory_missing")
        return []
    records: List[Dict] = []
    try:
        with file_path.open("r", encoding="utf-8") as handle:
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
        _record_quality_counter("alpha_quality_memory_missing")
        return []
    if stat_loaded:
        _record_quality_counter(stat_loaded)
    return records


def _normalize_memory_record(record: Dict) -> Dict:
    expression = str(record.get("expression") or record.get("alpha_key") or record.get("alpha_expression") or "").strip()
    features = record.get("features") if isinstance(record.get("features"), dict) else {}
    metrics = record.get("metrics") if isinstance(record.get("metrics"), dict) else {}
    labels = record.get("labels") if isinstance(record.get("labels"), dict) else {}
    operators = _list_strings(record.get("operators") or features.get("operators"))
    fields = _list_strings(record.get("fields") or features.get("fields"))
    lookbacks = [_safe_int(value) for value in (record.get("lookbacks") or features.get("lookbacks") or [])]
    lookbacks = [value for value in lookbacks if value is not None]
    if not operators and expression:
        operators = [name for name in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", expression)]
    if not lookbacks and expression:
        lookbacks = [_safe_int(value) for value in re.findall(r",\s*(\d+)\s*\)", expression)]
        lookbacks = [value for value in lookbacks if value is not None]
    return {
        "expression": _canonical_expression(expression),
        "operators": [operator.lower() for operator in operators],
        "fields": fields,
        "lookbacks": lookbacks,
        "template_family": str(record.get("template_family") or features.get("template_family") or "").strip(),
        "quality_tag": str(record.get("quality_tag") or labels.get("quality_tag") or "").strip().lower(),
        "metrics": metrics,
        "performance": _record_performance_score(metrics, str(record.get("quality_tag") or labels.get("quality_tag") or "")),
    }


def _list_strings(value: object) -> List[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(item).strip() for item in value if str(item or "").strip()]
    text = str(value).strip()
    return [text] if text else []


def _safe_int(value: object) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _safe_float(value: object) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _record_performance_score(metrics: Dict, quality_tag: str) -> float:
    sharpe = _safe_float(metrics.get("sharpe"))
    fitness = _safe_float(metrics.get("fitness"))
    returns = _safe_float(metrics.get("returns"))
    turnover = _safe_float(metrics.get("turnover"))
    drawdown = _safe_float(metrics.get("drawdown"))
    margin = _safe_float(metrics.get("margin"))
    score = 0.0
    if sharpe is not None:
        score += sharpe * 0.35
    if fitness is not None:
        score += fitness * 0.20
    if returns is not None:
        score += returns * 0.05
    if margin is not None:
        score += margin * 0.05
    if turnover is not None and turnover > 0.7:
        score -= 0.05
    if drawdown is not None and drawdown < -0.1:
        score -= 0.05
    tag = quality_tag.strip().lower()
    if tag == "elite":
        score += 0.20
    elif tag == "promising":
        score += 0.10
    elif tag in {"weak", "bad_pattern"}:
        score -= 0.10
    elif tag == "reverse_candidate":
        score -= 0.05
    return _clamp(score, -1.0, 1.0)


def _family_match_score(family: str, field: str) -> float:
    if not family:
        return 0.0
    inferred = get_family_for_field(field)
    if inferred == family:
        return 0.16
    if family in ECONOMIC_ALPHA_FAMILIES and not inferred:
        return 0.03
    return -0.08


def _historical_component(records: List[Dict], *, field: str = "", operator: str = "", lookback: Optional[int] = None) -> float:
    matches = []
    for record in records:
        if field and field not in record["fields"]:
            continue
        if operator and operator not in record["operators"]:
            continue
        if lookback is not None and lookback not in record["lookbacks"]:
            continue
        matches.append(record["performance"])
    if not matches:
        return 0.0
    return _clamp(sum(matches) / len(matches) * 0.16, -0.16, 0.16)


def _bad_pattern_penalty(
    patterns: List[Dict],
    *,
    family: str,
    field: str,
    operator: str,
    lookback: Optional[int],
) -> float:
    penalty = 0.0
    for pattern in patterns:
        scope = str(pattern.get("pattern_scope") or pattern.get("scope") or "").strip().lower()
        value = str(pattern.get("pattern_value") or pattern.get("value") or "").strip().lower()
        count = _safe_int(pattern.get("count")) or 1
        if not scope or not value:
            continue
        matched = False
        if scope in {"operator", "bad_operator"}:
            matched = value == operator
        elif scope in {"field", "bad_field"}:
            matched = value == field.lower()
        elif scope in {"lookback", "bad_lookback"}:
            matched = lookback is not None and value == str(lookback)
        elif scope in {"template_family", "family"}:
            matched = value == family.lower()
        elif scope in {"operator_field", "operator-field", "bad_operator_field"}:
            matched = operator in value and field.lower() in value
        elif scope in {"operator_lookback", "operator-lookback"}:
            matched = operator in value and lookback is not None and str(lookback) in value
        if matched:
            penalty -= min(0.30, 0.08 + 0.03 * max(0, count - 1))
    return _clamp(penalty, -0.45, 0.0)


def _heavy_operator_penalty(records: List[Dict], operator: str) -> float:
    if not is_heavy_operator(operator):
        return 0.0
    history = _historical_component(records, operator=operator)
    if history > 0.08:
        return -0.04
    return -0.14


def _duplicate_penalty(records: List[Dict], expression: str) -> float:
    canonical = _canonical_expression(expression)
    if not canonical:
        return 0.0
    if any(record["expression"] == canonical for record in records):
        return -0.35
    return 0.0


def _canonical_expression(expression: str) -> str:
    return re.sub(r"\s+", "", str(expression or "").strip().lower())


def _clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def _record_quality_counter(name: str, amount: int = 1) -> None:
    try:
        from .runtime_generation_stats import get_runtime_generation_stats

        get_runtime_generation_stats().increment(name, amount)
    except Exception:
        return
