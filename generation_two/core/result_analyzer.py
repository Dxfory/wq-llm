"""Read-only analysis helpers for historical backtest results."""

from __future__ import annotations

import hashlib
import os
import re
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


DEFAULT_DB_PATH = "generation_two_backtests.db"
RESULT_TABLE = "backtest_results"

KNOWN_RESULT_COLUMNS = (
    "alpha_id",
    "expression",
    "template",
    "alpha_expression",
    "sharpe",
    "returns",
    "fitness",
    "turnover",
    "drawdown",
    "margin",
    "status",
    "region",
    "neutralization",
    "test_period",
    "truncation",
    "created_at",
    "completed_at",
)

METRIC_COLUMNS = (
    "sharpe",
    "returns",
    "fitness",
    "turnover",
    "drawdown",
    "margin",
)

RESERVED_WORDS = {
    "nan",
    "inf",
    "true",
    "false",
    "none",
    "and",
    "or",
    "not",
}


def extract_operator_names(expression: str) -> List[str]:
    """Extract FASTEXPR-style function names from an expression."""
    if not isinstance(expression, str):
        return []
    names = []
    for match in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", expression):
        name = match.group(1).lower()
        if name.upper().startswith(("OPERATOR", "DATA_FIELD")):
            continue
        names.append(name)
    return names


def extract_lookbacks(expression: str) -> List[int]:
    """Extract positive integer arguments commonly used as lookbacks."""
    if not isinstance(expression, str):
        return []
    lookbacks = []
    for match in re.finditer(r"(?<![A-Za-z0-9_])-?\d+(?![A-Za-z0-9_])", expression):
        try:
            value = int(match.group(0))
        except ValueError:
            continue
        if value > 0:
            lookbacks.append(value)
    return lookbacks


def extract_field_names(expression: str) -> List[str]:
    """Extract likely field identifiers without building a compiler."""
    if not isinstance(expression, str):
        return []
    operators = set(extract_operator_names(expression))
    fields = []
    seen = set()
    for match in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", expression):
        token = match.group(1)
        lower = token.lower()
        end = match.end()
        if lower in operators or lower in RESERVED_WORDS:
            continue
        if token.upper().startswith(("OPERATOR", "DATA_FIELD")):
            continue
        if end < len(expression) and expression[end:].lstrip().startswith("("):
            continue
        if lower not in seen:
            fields.append(token)
            seen.add(lower)
    return fields


def infer_template_family(expression: str) -> str:
    """Infer a coarse expression family from operators."""
    operators = extract_operator_names(expression)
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
    if "reverse" in op_set:
        return "reverse_wrapper"
    return operators[0]


def infer_field_family(field_name: str) -> str:
    """Infer a coarse field family from a field identifier."""
    text = str(field_name or "").lower()
    if not text:
        return "unknown"
    keyword_map = (
        ("price_volume", ("price", "close", "open", "high", "low", "volume", "vwap", "turnover", "return")),
        ("analyst_estimate", ("eps", "estimate", "forecast", "revision", "analyst")),
        ("fundamental_income", ("sales", "revenue", "income", "earnings", "profit", "margin")),
        ("fundamental_balance", ("asset", "liabil", "debt", "cash", "book", "equity")),
        ("model", ("model", "score", "alpha", "prediction")),
        ("risk", ("risk", "beta", "volatility", "std")),
        ("news_event", ("news", "event", "headline", "sentiment")),
    )
    for family, keywords in keyword_map:
        if any(keyword in text for keyword in keywords):
            return family
    return "other"


def canonicalize_expression(expression: str) -> str:
    """Normalize expression text for stable hashing."""
    if not isinstance(expression, str):
        return ""
    expression = expression.replace("`", "").strip().lower()
    return re.sub(r"\s+", " ", expression)


def expression_hash(expression: str) -> str:
    canonical = canonicalize_expression(expression)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16] if canonical else ""


class ResultAnalyzer:
    """Read-only analyzer for Generation Two backtest results."""

    def __init__(self, db_path: os.PathLike | str = DEFAULT_DB_PATH):
        self.db_path = str(db_path)

    def analyze(self, limit: Optional[int] = None) -> Dict[str, Any]:
        if not Path(self.db_path).exists():
            return self._empty_summary(missing_db=True)

        try:
            conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
            conn.row_factory = sqlite3.Row
        except sqlite3.Error as exc:
            summary = self._empty_summary(missing_db=False)
            summary["errors"].append(f"open_failed: {exc}")
            return summary

        try:
            if not self._table_exists(conn, RESULT_TABLE):
                return self._empty_summary(missing_table=True)

            available_columns = self._table_columns(conn, RESULT_TABLE)
            selected_columns = [column for column in KNOWN_RESULT_COLUMNS if column in available_columns]
            if not selected_columns:
                return self._empty_summary(available_columns=available_columns)

            rows = self._read_rows(conn, selected_columns, limit=limit)
            return self._summarize_rows(rows, available_columns)
        except sqlite3.Error as exc:
            summary = self._empty_summary()
            summary["errors"].append(f"read_failed: {exc}")
            return summary
        finally:
            conn.close()

    def _table_exists(self, conn: sqlite3.Connection, table_name: str) -> bool:
        row = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
            (table_name,),
        ).fetchone()
        return row is not None

    def _table_columns(self, conn: sqlite3.Connection, table_name: str) -> List[str]:
        return [row["name"] for row in conn.execute(f"PRAGMA table_info({table_name})")]

    def _read_rows(self, conn: sqlite3.Connection, columns: List[str], limit: Optional[int]) -> List[Dict[str, Any]]:
        quoted = ", ".join(f'"{column}"' for column in columns)
        sql = f"SELECT {quoted} FROM {RESULT_TABLE}"
        if limit is not None:
            sql += " LIMIT ?"
            rows = conn.execute(sql, (int(limit),)).fetchall()
        else:
            rows = conn.execute(sql).fetchall()
        return [dict(row) for row in rows]

    def _summarize_rows(self, rows: List[Dict[str, Any]], available_columns: List[str]) -> Dict[str, Any]:
        records = [self._normalize_record(row) for row in rows]
        sharpe_values = [record["metrics"]["sharpe"] for record in records if record["metrics"]["sharpe"] is not None]
        completed = [record for record in records if _is_completed(record)]

        summary = self._empty_summary(available_columns=available_columns)
        summary.update(
            {
                "total_rows": len(records),
                "completed_results": len(completed),
                "rows_with_sharpe": len(sharpe_values),
                "positive_sharpe_count": sum(1 for value in sharpe_values if value > 0),
                "negative_sharpe_count": sum(1 for value in sharpe_values if value < 0),
                "avg_sharpe": _avg(sharpe_values),
                "best_sharpe": max(sharpe_values) if sharpe_values else None,
                "worst_sharpe": min(sharpe_values) if sharpe_values else None,
                "records": records,
            }
        )

        with_sharpe = [record for record in records if record["metrics"]["sharpe"] is not None]
        summary["top_alpha_records"] = _trim_records(
            sorted(with_sharpe, key=lambda record: record["metrics"]["sharpe"], reverse=True)[:10]
        )
        summary["bottom_alpha_records"] = _trim_records(
            sorted(with_sharpe, key=lambda record: record["metrics"]["sharpe"])[:10]
        )
        summary["reverse_candidates"] = _trim_records(
            [record for record in with_sharpe if record["metrics"]["sharpe"] <= -0.5]
        )

        summary["operator_stats"] = _feature_stats(records, lambda record: record["features"]["operators"])
        summary["field_stats"] = _feature_stats(records, lambda record: record["features"]["fields"])
        summary["field_family_stats"] = _feature_stats(records, lambda record: record["features"]["field_families"])
        summary["lookback_stats"] = _feature_stats(records, lambda record: [str(v) for v in record["features"]["lookbacks"]])
        summary["template_family_stats"] = _feature_stats(records, lambda record: [record["features"]["template_family"]])
        return summary

    def _normalize_record(self, row: Dict[str, Any]) -> Dict[str, Any]:
        expression = _first_present(row, ("expression", "alpha_expression", "template"))
        operators = extract_operator_names(expression)
        fields = extract_field_names(expression)
        lookbacks = extract_lookbacks(expression)
        field_families = sorted({infer_field_family(field) for field in fields})
        metrics = {name: _to_float(row.get(name)) for name in METRIC_COLUMNS}
        alpha_id = _to_str(row.get("alpha_id"))
        alpha_key = alpha_id or expression_hash(expression) or hashlib.sha256(repr(row).encode("utf-8")).hexdigest()[:16]
        return {
            "alpha_key": alpha_key,
            "alpha_id": alpha_id,
            "expression": expression,
            "canonical_expression": canonicalize_expression(expression),
            "expression_hash": expression_hash(expression),
            "metrics": metrics,
            "status": _to_str(row.get("status")),
            "region": _to_str(row.get("region")),
            "neutralization": _to_str(row.get("neutralization")),
            "test_period": _to_str(row.get("test_period")),
            "truncation": _to_str(row.get("truncation")),
            "created_at": _to_str(row.get("created_at")),
            "completed_at": _to_str(row.get("completed_at")),
            "features": {
                "operators": operators,
                "fields": fields,
                "lookbacks": lookbacks,
                "template_family": infer_template_family(expression),
                "field_families": field_families,
            },
        }

    def _empty_summary(self, **overrides: Any) -> Dict[str, Any]:
        summary = {
            "db_path": self.db_path,
            "source_table": RESULT_TABLE,
            "missing_db": False,
            "missing_table": False,
            "available_columns": [],
            "errors": [],
            "total_rows": 0,
            "completed_results": 0,
            "rows_with_sharpe": 0,
            "positive_sharpe_count": 0,
            "negative_sharpe_count": 0,
            "avg_sharpe": None,
            "best_sharpe": None,
            "worst_sharpe": None,
            "top_alpha_records": [],
            "bottom_alpha_records": [],
            "reverse_candidates": [],
            "operator_stats": {},
            "field_stats": {},
            "field_family_stats": {},
            "lookback_stats": {},
            "template_family_stats": {},
            "records": [],
        }
        summary.update(overrides)
        return summary


def analyze_backtest_results(db_path: os.PathLike | str = DEFAULT_DB_PATH, limit: Optional[int] = None) -> Dict[str, Any]:
    return ResultAnalyzer(db_path).analyze(limit=limit)


def _feature_stats(records: Iterable[Dict[str, Any]], extractor) -> Dict[str, Dict[str, Any]]:
    grouped = defaultdict(list)
    for record in records:
        sharpe = record["metrics"].get("sharpe")
        for value in extractor(record) or []:
            if value not in (None, ""):
                grouped[str(value)].append(sharpe)

    return {key: _stats(values) for key, values in sorted(grouped.items())}


def _stats(values: List[Optional[float]]) -> Dict[str, Any]:
    numeric = [value for value in values if value is not None]
    return {
        "count": len(values),
        "avg_sharpe": _avg(numeric),
        "best_sharpe": max(numeric) if numeric else None,
        "positive_count": sum(1 for value in numeric if value > 0),
        "negative_count": sum(1 for value in numeric if value < 0),
    }


def _trim_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    trimmed = []
    for record in records:
        trimmed.append(
            {
                "alpha_key": record["alpha_key"],
                "alpha_id": record["alpha_id"],
                "expression": record["expression"],
                "metrics": record["metrics"],
                "features": record["features"],
                "status": record["status"],
                "region": record["region"],
            }
        )
    return trimmed


def _is_completed(record: Dict[str, Any]) -> bool:
    status = str(record.get("status") or "").strip().lower()
    if status in {"completed", "complete", "success", "successful", "done"}:
        return True
    if record.get("completed_at"):
        return True
    return any(value is not None for value in record.get("metrics", {}).values())


def _avg(values: List[float]) -> Optional[float]:
    return sum(values) / len(values) if values else None


def _to_float(value: Any) -> Optional[float]:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_str(value: Any) -> Optional[str]:
    if value in (None, ""):
        return None
    return str(value)


def _first_present(row: Dict[str, Any], names: Iterable[str]) -> str:
    for name in names:
        value = row.get(name)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""
