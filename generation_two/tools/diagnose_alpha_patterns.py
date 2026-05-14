"""Read-only Pattern Diagnosis Tool v1 for Generation Two backtests."""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = str(ROOT / "generation_two_backtests.db")
DEFAULT_OUT_PATH = str(ROOT / "generation_two" / "memory" / "pattern_diagnosis_latest.json")
RESULT_TABLE = "backtest_results"

KNOWN_COLUMNS = (
    "id",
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
    "timestamp",
)

METRIC_COLUMNS = ("sharpe", "returns", "fitness", "turnover", "drawdown", "margin")
HEAVY_OPERATORS = {"ts_corr", "ts_covariance", "ts_regression"}
MIN_MAX_OPERATORS = {"ts_min", "ts_max"}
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


def _contains_any(text: str, keywords: Sequence[str]) -> bool:
    return any(keyword in text for keyword in keywords)


def infer_template_family(expression: str) -> str:
    operators = extract_operators(expression)
    if not operators:
        return "unknown"
    op_set = set(operators)
    if HEAVY_OPERATORS & op_set:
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
    return {
        "operators": extract_operators(expression),
        "fields": fields,
        "lookbacks": extract_lookbacks(expression),
        "template_family": infer_template_family(expression),
        "field_families": sorted({infer_field_family(field) for field in fields}),
    }


def diagnose_patterns(
    db_path: str | Path = DEFAULT_DB_PATH,
    *,
    limit: int = 30,
    since_id: Optional[int] = None,
    min_count: int = 2,
) -> Dict[str, Any]:
    db_path = str(db_path)
    if not Path(db_path).exists():
        return _empty_report(db_path, missing_db=True, limit=limit, since_id=since_id, min_count=min_count)

    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
    except sqlite3.Error as exc:
        report = _empty_report(db_path, limit=limit, since_id=since_id, min_count=min_count)
        report["errors"].append(f"open_failed: {exc}")
        return report

    try:
        if not _table_exists(conn):
            return _empty_report(db_path, missing_table=True, limit=limit, since_id=since_id, min_count=min_count)
        columns = _table_columns(conn)
        rows = _read_rows(conn, columns, limit=limit, since_id=since_id)
        return _summarize_rows(rows, db_path, columns, limit=limit, since_id=since_id, min_count=min_count)
    except sqlite3.Error as exc:
        report = _empty_report(db_path, limit=limit, since_id=since_id, min_count=min_count)
        report["errors"].append(f"read_failed: {exc}")
        return report
    finally:
        conn.close()


def write_report(report: Dict[str, Any], out_path: str | Path = DEFAULT_OUT_PATH) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return path


def format_terminal_report(report: Dict[str, Any]) -> str:
    lines = [
        "Pattern Diagnosis Report",
        f"DB: {report.get('db_path')}",
        f"Rows analyzed: {report.get('total_rows', 0)}",
        f"Rows with Sharpe: {report.get('rows_with_sharpe', 0)}",
        f"Positive Sharpe: {report.get('positive_count', 0)}",
        f"Negative Sharpe: {report.get('negative_count', 0)}",
        f"Average Sharpe: {_fmt(report.get('avg_sharpe'))}",
        f"Best Sharpe: {_fmt(report.get('best_sharpe'))}",
        f"Worst Sharpe: {_fmt(report.get('worst_sharpe'))}",
    ]
    if report.get("missing_db"):
        lines.append("Status: database missing; safe empty report returned")
    if report.get("missing_table"):
        lines.append("Status: backtest_results table missing; safe empty report returned")
    lines.extend(_format_stat_section("Top Operators", report.get("operator_performance", [])))
    lines.extend(_format_stat_section("Top Field Families", report.get("field_family_performance", [])))
    lines.append("Recommendations:")
    recommendations = report.get("recommendations") or []
    if recommendations:
        lines.extend(f"- {item}" for item in recommendations)
    else:
        lines.append("- No recommendations available from the current sample.")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Diagnose historical alpha pattern performance.")
    parser.add_argument("--db", default=DEFAULT_DB_PATH, help="Path to repo-root generation_two_backtests.db")
    parser.add_argument("--limit", type=int, default=30, help="Maximum rows to analyze")
    parser.add_argument("--since-id", type=int, default=None, help="Only analyze rows with id greater than this value")
    parser.add_argument("--min-count", type=int, default=2, help="Minimum count for bad-pattern and recommendation signals")
    parser.add_argument("--out", default=DEFAULT_OUT_PATH, help="Path for JSON report output")
    parser.add_argument("--json", action="store_true", help="Print JSON instead of the readable terminal report")
    args = parser.parse_args(argv)

    report = diagnose_patterns(args.db, limit=args.limit, since_id=args.since_id, min_count=args.min_count)
    out_path = write_report(report, args.out)
    report["output_path"] = str(out_path)

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(format_terminal_report(report))
        print(f"JSON report: {out_path}")
    return 0


def _table_exists(conn: sqlite3.Connection) -> bool:
    row = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
        (RESULT_TABLE,),
    ).fetchone()
    return row is not None


def _table_columns(conn: sqlite3.Connection) -> List[str]:
    return [row["name"] for row in conn.execute(f"PRAGMA table_info({RESULT_TABLE})")]


def _read_rows(
    conn: sqlite3.Connection,
    columns: List[str],
    *,
    limit: int,
    since_id: Optional[int],
) -> List[Dict[str, Any]]:
    selected = [column for column in KNOWN_COLUMNS if column in columns]
    if not selected:
        selected = [columns[0]] if columns else []
    if not selected:
        return []

    quoted = ", ".join(f'"{column}"' for column in selected)
    sql = f"SELECT {quoted} FROM {RESULT_TABLE}"
    params: List[Any] = []
    if since_id is not None and "id" in columns:
        sql += ' WHERE "id" > ?'
        params.append(int(since_id))
    if "id" in columns:
        sql += ' ORDER BY "id" DESC'
    if limit and limit > 0:
        sql += " LIMIT ?"
        params.append(int(limit))
    return [dict(row) for row in conn.execute(sql, params).fetchall()]


def _summarize_rows(
    rows: List[Dict[str, Any]],
    db_path: str,
    available_columns: List[str],
    *,
    limit: int,
    since_id: Optional[int],
    min_count: int,
) -> Dict[str, Any]:
    records = [_normalize_record(row) for row in rows]
    sharpe_values = [record["metrics"]["sharpe"] for record in records if record["metrics"]["sharpe"] is not None]
    with_sharpe = [record for record in records if record["metrics"]["sharpe"] is not None]

    report = _empty_report(db_path, limit=limit, since_id=since_id, min_count=min_count)
    report.update(
        {
            "available_columns": available_columns,
            "total_rows": len(records),
            "rows_with_sharpe": len(sharpe_values),
            "positive_count": sum(1 for value in sharpe_values if value > 0),
            "negative_count": sum(1 for value in sharpe_values if value < 0),
            "avg_sharpe": _avg(sharpe_values),
            "best_sharpe": max(sharpe_values) if sharpe_values else None,
            "worst_sharpe": min(sharpe_values) if sharpe_values else None,
            "top_alpha_records": _trim_records(
                sorted(with_sharpe, key=lambda record: record["metrics"]["sharpe"], reverse=True)[:10]
            ),
            "bottom_alpha_records": _trim_records(
                sorted(with_sharpe, key=lambda record: record["metrics"]["sharpe"])[:10]
            ),
        }
    )

    report["operator_performance"] = _feature_stats(records, lambda record: record["features"]["operators"])
    report["lookback_performance"] = _feature_stats(
        records, lambda record: [str(value) for value in record["features"]["lookbacks"]]
    )
    report["field_performance"] = _feature_stats(records, lambda record: record["features"]["fields"])
    report["field_family_performance"] = _feature_stats(
        records, lambda record: record["features"]["field_families"]
    )
    report["template_family_performance"] = _feature_stats(
        records, lambda record: [record["features"]["template_family"]]
    )
    report["candidate_bad_patterns"] = _candidate_bad_patterns(report, min_count)
    report["recommendations"] = _recommendations(report, min_count)
    return report


def _normalize_record(row: Dict[str, Any]) -> Dict[str, Any]:
    expression = _first_present(row, ("expression", "alpha_expression", "template"))
    features = parse_expression(expression)
    return {
        "id": row.get("id"),
        "alpha_id": _to_str(row.get("alpha_id")),
        "expression": expression,
        "metrics": {name: _to_float(row.get(name)) for name in METRIC_COLUMNS},
        "status": _to_str(row.get("status")),
        "region": _to_str(row.get("region")),
        "neutralization": _to_str(row.get("neutralization")),
        "test_period": _to_str(row.get("test_period")),
        "truncation": _to_str(row.get("truncation")),
        "created_at": _to_str(row.get("created_at") or row.get("timestamp")),
        "completed_at": _to_str(row.get("completed_at")),
        "features": features,
    }


def _feature_stats(records: Iterable[Dict[str, Any]], extractor: Callable[[Dict[str, Any]], Iterable[Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[str, List[Optional[float]]] = defaultdict(list)
    for record in records:
        sharpe = record["metrics"].get("sharpe")
        for value in sorted({str(item) for item in extractor(record) or [] if item not in (None, "")}):
            grouped[value].append(sharpe)
    stats = []
    for value, sharpes in grouped.items():
        numeric = [sharpe for sharpe in sharpes if sharpe is not None]
        stats.append(
            {
                "value": value,
                "count": len(sharpes),
                "rows_with_sharpe": len(numeric),
                "avg_sharpe": _avg(numeric),
                "best_sharpe": max(numeric) if numeric else None,
                "worst_sharpe": min(numeric) if numeric else None,
                "positive_count": sum(1 for sharpe in numeric if sharpe > 0),
                "negative_count": sum(1 for sharpe in numeric if sharpe < 0),
            }
        )
    return sorted(stats, key=lambda item: (item["avg_sharpe"] is None, -(item["avg_sharpe"] or 0), item["value"]))


def _candidate_bad_patterns(report: Dict[str, Any], min_count: int) -> List[Dict[str, Any]]:
    patterns: List[Dict[str, Any]] = []
    sections = (
        ("operator", "operator_performance"),
        ("lookback", "lookback_performance"),
        ("field", "field_performance"),
        ("field_family", "field_family_performance"),
        ("template_family", "template_family_performance"),
    )
    for scope, key in sections:
        for stat in report.get(key, []):
            avg_sharpe = stat.get("avg_sharpe")
            if stat.get("count", 0) < min_count or avg_sharpe is None or avg_sharpe >= 0:
                continue
            if stat.get("negative_count", 0) < stat.get("positive_count", 0):
                continue
            patterns.append(
                {
                    "pattern_scope": scope,
                    "pattern_value": stat["value"],
                    "count": stat["count"],
                    "avg_sharpe": avg_sharpe,
                    "best_sharpe": stat.get("best_sharpe"),
                    "negative_count": stat.get("negative_count", 0),
                    "reason": "repeated non-positive Sharpe pattern in analyzed rows",
                }
            )
    return sorted(patterns, key=lambda item: (item["avg_sharpe"], -item["count"], item["pattern_scope"]))


def _recommendations(report: Dict[str, Any], min_count: int) -> List[str]:
    recommendations: List[str] = []
    for label, key in (
        ("operators", "operator_performance"),
        ("lookbacks", "lookback_performance"),
        ("field families", "field_family_performance"),
    ):
        good = _values_by_signal(report.get(key, []), min_count=min_count, positive=True)
        bad = _values_by_signal(report.get(key, []), min_count=min_count, positive=False)
        if good:
            recommendations.append(f"Increase tested share of {label}: {', '.join(good[:5])}.")
        if bad:
            recommendations.append(f"Reduce or review {label}: {', '.join(bad[:5])}.")

    operator_values = {stat["value"]: stat for stat in report.get("operator_performance", [])}
    heavy_used = HEAVY_OPERATORS & set(operator_values)
    if heavy_used:
        weak_heavy = [
            op for op in sorted(heavy_used) if (operator_values[op].get("avg_sharpe") or 0) <= 0
        ]
        if weak_heavy:
            recommendations.append(
                "Heavy operator warning: keep "
                + ", ".join(weak_heavy)
                + " rare until stronger historical evidence appears."
            )
    min_max_used = MIN_MAX_OPERATORS & set(operator_values)
    if min_max_used:
        weak_min_max = [
            op for op in sorted(min_max_used) if (operator_values[op].get("avg_sharpe") or 0) <= 0
        ]
        if weak_min_max:
            recommendations.append(
                "ts_min/ts_max warning: reduce "
                + ", ".join(weak_min_max)
                + " if recent runs continue to underperform."
            )
    if not report.get("rows_with_sharpe"):
        recommendations.append("No Sharpe-bearing rows found; collect completed simulations before pattern decisions.")
    return recommendations


def _values_by_signal(stats: List[Dict[str, Any]], *, min_count: int, positive: bool) -> List[str]:
    values = []
    for stat in stats:
        avg_sharpe = stat.get("avg_sharpe")
        if stat.get("count", 0) < min_count or avg_sharpe is None:
            continue
        if positive and avg_sharpe > 0 and stat.get("positive_count", 0) >= stat.get("negative_count", 0):
            values.append(stat["value"])
        if not positive and avg_sharpe < 0 and stat.get("negative_count", 0) >= stat.get("positive_count", 0):
            values.append(stat["value"])
    return values


def _trim_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    trimmed = []
    for record in records:
        trimmed.append(
            {
                "id": record.get("id"),
                "alpha_id": record.get("alpha_id"),
                "expression": record.get("expression"),
                "metrics": record.get("metrics"),
                "features": record.get("features"),
                "status": record.get("status"),
                "region": record.get("region"),
            }
        )
    return trimmed


def _empty_report(db_path: str, **overrides: Any) -> Dict[str, Any]:
    report = {
        "db_path": str(db_path),
        "source_table": RESULT_TABLE,
        "missing_db": False,
        "missing_table": False,
        "available_columns": [],
        "errors": [],
        "limit": 30,
        "since_id": None,
        "min_count": 2,
        "total_rows": 0,
        "rows_with_sharpe": 0,
        "positive_count": 0,
        "negative_count": 0,
        "avg_sharpe": None,
        "best_sharpe": None,
        "worst_sharpe": None,
        "operator_performance": [],
        "lookback_performance": [],
        "field_performance": [],
        "field_family_performance": [],
        "template_family_performance": [],
        "top_alpha_records": [],
        "bottom_alpha_records": [],
        "candidate_bad_patterns": [],
        "recommendations": ["No Sharpe-bearing rows found; collect completed simulations before pattern decisions."],
    }
    report.update(overrides)
    return report


def _first_present(row: Dict[str, Any], names: Iterable[str]) -> str:
    for name in names:
        value = row.get(name)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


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


def _fmt(value: Any) -> str:
    return "n/a" if value is None else f"{float(value):.4f}"


def _format_stat_section(title: str, stats: List[Dict[str, Any]]) -> List[str]:
    lines = [f"{title}:"]
    if not stats:
        lines.append("- n/a")
        return lines
    for stat in stats[:5]:
        lines.append(
            f"- {stat['value']}: count={stat['count']} avg_sharpe={_fmt(stat.get('avg_sharpe'))}"
        )
    return lines


if __name__ == "__main__":
    raise SystemExit(main())
