"""Read-only CLI for Regular Alpha quality and overfitting risk scoring."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "generation_two" / "core"
DEFAULT_DB_PATH = str(ROOT / "generation_two_backtests.db")
DEFAULT_FEEDBACK_PATH = str(ROOT / "generation_two" / "memory" / "failure_feedback.jsonl")
DEFAULT_ELITE_PATH = str(ROOT / "generation_two" / "memory" / "elite_seed_pool.jsonl")
DEFAULT_OUT_PATH = str(ROOT / "generation_two" / "memory" / "ra_quality_scores.jsonl")
RESULT_TABLE = "backtest_results"

KNOWN_COLUMNS = (
    "id",
    "alpha_id",
    "template",
    "expression",
    "alpha_expression",
    "sharpe",
    "fitness",
    "returns",
    "turnover",
    "drawdown",
    "max_drawdown",
    "margin",
    "longCount",
    "shortCount",
    "long_count",
    "short_count",
    "success",
    "checks",
    "error_message",
    "created_at",
    "timestamp",
    "raw_data",
)


def _load_sidecar_module(name: str):
    path = CORE_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_gate = _load_sidecar_module("ra_quality_gate")


def score_ra_quality(
    db_path: str | Path = DEFAULT_DB_PATH,
    *,
    feedback_path: str | Path = DEFAULT_FEEDBACK_PATH,
    elite_path: str | Path = DEFAULT_ELITE_PATH,
    limit: Optional[int] = 300,
    since_id: Optional[int] = None,
    min_sharpe_soft: float = 0.5,
    min_sharpe_elite: float = 1.0,
) -> Dict[str, Any]:
    db_path = str(db_path)
    result = _empty_result(
        db_path,
        feedback_path=str(feedback_path),
        elite_path=str(elite_path),
        limit=limit,
        since_id=since_id,
        min_sharpe_soft=min_sharpe_soft,
        min_sharpe_elite=min_sharpe_elite,
    )
    if not Path(db_path).exists():
        result["missing_db"] = True
        return result

    feedback_index = _gate.load_feedback_labels(str(feedback_path))
    elite_members = _gate.load_elite_members(str(elite_path))
    result["feedback_label_keys_loaded"] = len(feedback_index)
    result["elite_member_keys_loaded"] = len(elite_members)

    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
    except sqlite3.Error as exc:
        result["errors"].append(f"open_failed: {exc}")
        return result

    try:
        if not _table_exists(conn):
            result["missing_table"] = True
            return result
        columns = _table_columns(conn)
        result["available_columns"] = columns
        rows = _read_rows(conn, columns, limit=limit, since_id=since_id)
        result["rows_scored"] = len(rows)
        records = []
        for row in rows:
            normalized = _normalize_row(row)
            labels = _gate.labels_for_row(normalized, feedback_index)
            records.append(
                _gate.score_alpha_record(
                    normalized,
                    feedback_labels=labels,
                    elite_member=_gate.is_elite_member(normalized, elite_members),
                    min_sharpe_soft=min_sharpe_soft,
                    min_sharpe_elite=min_sharpe_elite,
                )
            )
        result["quality_records"] = records
        result["output_records_written"] = len(records)
        result["action_distribution"] = dict(Counter(record["action"] for record in records))
        result["average_quality_score"] = _average(record.get("quality_score") for record in records)
        result["average_risk_score"] = _average(record.get("risk_score") for record in records)
        return result
    except sqlite3.Error as exc:
        result["errors"].append(f"read_failed: {exc}")
        return result
    finally:
        conn.close()


def write_jsonl(path: str | Path, records: Sequence[Dict[str, Any]]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = out_path.with_name(out_path.name + ".tmp")
    with temp_path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    os.replace(temp_path, out_path)
    return out_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Score RA quality and overfitting risk from historical results.")
    parser.add_argument("--db", default=DEFAULT_DB_PATH, help="Path to repo-root generation_two_backtests.db")
    parser.add_argument("--feedback", default=DEFAULT_FEEDBACK_PATH, help="Failure feedback JSONL path")
    parser.add_argument("--out", default=DEFAULT_OUT_PATH, help="Output RA quality scores JSONL path")
    parser.add_argument("--limit", type=int, default=300, help="Maximum DB rows to score")
    parser.add_argument("--since-id", type=int, default=None, help="Only score rows with id greater than this value")
    parser.add_argument("--min-sharpe-soft", type=float, default=0.5, help="Soft positive Sharpe threshold")
    parser.add_argument("--min-sharpe-elite", type=float, default=1.0, help="Elite Sharpe threshold")
    parser.add_argument("--json", action="store_true", help="Print machine-readable summary")
    args = parser.parse_args(argv)

    result = score_ra_quality(
        args.db,
        feedback_path=args.feedback,
        limit=args.limit,
        since_id=args.since_id,
        min_sharpe_soft=args.min_sharpe_soft,
        min_sharpe_elite=args.min_sharpe_elite,
    )
    out_path = write_jsonl(args.out, result["quality_records"])
    result["out_path"] = str(out_path)

    printable = dict(result)
    printable.pop("quality_records", None)
    if args.json:
        print(json.dumps(printable, indent=2, sort_keys=True))
    else:
        print(format_summary(printable))
    return 0


def format_summary(result: Dict[str, Any]) -> str:
    lines = [
        "RA Quality Gate Summary",
        f"DB: {result.get('db_path')}",
        f"Rows scored: {result.get('rows_scored', 0)}",
        f"Output records written: {result.get('output_records_written', 0)}",
        f"Action distribution: {result.get('action_distribution', {})}",
        f"Average quality_score: {result.get('average_quality_score')}",
        f"Average risk_score: {result.get('average_risk_score')}",
        f"Out: {result.get('out_path')}",
    ]
    if result.get("missing_db"):
        lines.append("Status: database missing; wrote empty quality score file")
    if result.get("missing_table"):
        lines.append("Status: backtest_results table missing")
    if result.get("errors"):
        lines.append(f"Errors: {len(result['errors'])} non-fatal issue(s)")
    return "\n".join(lines)


def _normalize_row(row: Dict[str, Any]) -> Dict[str, Any]:
    normalized = dict(row)
    raw = _safe_json_loads(row.get("raw_data"))
    metrics = raw.get("metrics") if isinstance(raw.get("metrics"), dict) else {}
    for key in ("sharpe", "fitness", "returns", "turnover", "drawdown", "margin"):
        if normalized.get(key) in (None, "") and key in metrics:
            normalized[key] = metrics.get(key)
    for key in ("longCount", "shortCount", "long_count", "short_count"):
        if normalized.get(key) in (None, "") and key in raw:
            normalized[key] = raw.get(key)
    return normalized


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
    limit: Optional[int],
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
    if limit is not None and limit > 0:
        sql += " LIMIT ?"
        params.append(int(limit))
    return [dict(row) for row in conn.execute(sql, params).fetchall()]


def _safe_json_loads(value: Any) -> Dict[str, Any]:
    if not isinstance(value, str) or not value.strip():
        return {}
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _average(values: Sequence[Any]) -> Optional[float]:
    numbers = [float(value) for value in values if value is not None]
    if not numbers:
        return None
    return round(sum(numbers) / len(numbers), 6)


def _empty_result(db_path: str, **overrides: Any) -> Dict[str, Any]:
    result = {
        "db_path": str(db_path),
        "source_table": RESULT_TABLE,
        "feedback_path": DEFAULT_FEEDBACK_PATH,
        "elite_path": DEFAULT_ELITE_PATH,
        "missing_db": False,
        "missing_table": False,
        "available_columns": [],
        "errors": [],
        "limit": 300,
        "since_id": None,
        "min_sharpe_soft": 0.5,
        "min_sharpe_elite": 1.0,
        "feedback_label_keys_loaded": 0,
        "elite_member_keys_loaded": 0,
        "rows_scored": 0,
        "quality_records": [],
        "output_records_written": 0,
        "action_distribution": {},
        "average_quality_score": None,
        "average_risk_score": None,
    }
    result.update(overrides)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
