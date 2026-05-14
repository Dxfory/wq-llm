"""Read-only parser for submission checks and simulation failure feedback."""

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
DEFAULT_OUT_PATH = str(ROOT / "generation_two" / "memory" / "failure_feedback.jsonl")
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
    "margin",
    "success",
    "error_message",
    "checks",
    "status",
    "raw_data",
    "created_at",
    "timestamp",
)


def _load_sidecar_module(name: str):
    path = CORE_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_feedback = _load_sidecar_module("feedback_classifier")


def parse_feedback(
    db_path: str | Path = DEFAULT_DB_PATH,
    *,
    limit: Optional[int] = None,
    since_id: Optional[int] = None,
    log_file: Optional[str | Path] = None,
    include_success: bool = False,
) -> Dict[str, Any]:
    result = _empty_result(str(db_path), limit=limit, since_id=since_id, include_success=include_success)
    db_records, db_stats = _records_from_db(db_path, limit=limit, since_id=since_id, include_success=include_success)
    result.update(db_stats)
    log_records, log_stats = _records_from_log(log_file) if log_file else ([], {"log_lines_scanned": 0, "log_missing": False})
    result.update(log_stats)
    records = _feedback.deduplicate_feedback_records(db_records + log_records)
    result["feedback_records"] = records
    result["feedback_records_written"] = len(records)
    result["label_distribution"] = dict(Counter(record["failure_label"] for record in records))
    return result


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
    parser = argparse.ArgumentParser(description="Parse submission checks and write structured failure feedback JSONL.")
    parser.add_argument("--db", default=DEFAULT_DB_PATH, help="Path to repo-root generation_two_backtests.db")
    parser.add_argument("--out", default=DEFAULT_OUT_PATH, help="Output failure feedback JSONL path")
    parser.add_argument("--limit", type=int, default=None, help="Maximum DB rows to scan")
    parser.add_argument("--since-id", type=int, default=None, help="Only scan DB rows with id greater than this value")
    parser.add_argument("--log-file", default=None, help="Optional text log file to parse")
    parser.add_argument("--include-success", action="store_true", help="Include success rows with no failure messages")
    parser.add_argument("--json", action="store_true", help="Print machine-readable summary")
    args = parser.parse_args(argv)

    result = parse_feedback(
        args.db,
        limit=args.limit,
        since_id=args.since_id,
        log_file=args.log_file,
        include_success=args.include_success,
    )
    out_path = write_jsonl(args.out, result["feedback_records"])
    result["out_path"] = str(out_path)

    printable = dict(result)
    printable.pop("feedback_records", None)
    if args.json:
        print(json.dumps(printable, indent=2, sort_keys=True))
    else:
        print(format_summary(printable))
    return 0


def format_summary(result: Dict[str, Any]) -> str:
    lines = [
        "Submission Feedback Summary",
        f"DB: {result['db_path']}",
        f"Database rows scanned: {result['database_rows_scanned']}",
        f"Feedback records written: {result['feedback_records_written']}",
        f"Malformed raw_data rows: {result['malformed_raw_data_count']}",
        f"Label distribution: {result['label_distribution']}",
        f"Out: {result.get('out_path')}",
    ]
    if result.get("missing_db"):
        lines.append("Status: database missing; wrote feedback from other inputs only")
    if result.get("missing_table"):
        lines.append("Status: backtest_results table missing")
    if result.get("log_missing"):
        lines.append("Status: log file missing")
    if result.get("errors"):
        lines.append(f"Errors: {len(result['errors'])} non-fatal issue(s)")
    return "\n".join(lines)


def _records_from_db(
    db_path: str | Path,
    *,
    limit: Optional[int],
    since_id: Optional[int],
    include_success: bool,
) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    db_path = str(db_path)
    stats = {
        "missing_db": False,
        "missing_table": False,
        "available_columns": [],
        "database_rows_scanned": 0,
        "malformed_raw_data_count": 0,
        "errors": [],
    }
    if not Path(db_path).exists():
        stats["missing_db"] = True
        return [], stats
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
    except sqlite3.Error as exc:
        stats["errors"].append(f"open_failed: {exc}")
        return [], stats

    try:
        if not _table_exists(conn):
            stats["missing_table"] = True
            return [], stats
        columns = _table_columns(conn)
        stats["available_columns"] = columns
        rows = _read_rows(conn, columns, limit=limit, since_id=since_id)
        stats["database_rows_scanned"] = len(rows)
        records: List[Dict[str, Any]] = []
        for row in rows:
            if _is_malformed_json(row.get("raw_data")):
                stats["malformed_raw_data_count"] += 1
            records.extend(_feedback.feedback_records_from_row(row, include_success=include_success))
        return records, stats
    except sqlite3.Error as exc:
        stats["errors"].append(f"read_failed: {exc}")
        return [], stats
    finally:
        conn.close()


def _records_from_log(log_file: str | Path) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    path = Path(log_file)
    stats = {"log_lines_scanned": 0, "log_missing": False}
    if not path.exists():
        stats["log_missing"] = True
        return [], stats
    records = []
    for index, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
        if not line.strip():
            continue
        stats["log_lines_scanned"] += 1
        records.append(
            _feedback.feedback_for_message(
                line,
                source_row={"id": f"log:{index}", "error_message": line},
            )
        )
    return records, stats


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


def _is_malformed_json(value: Any) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        json.loads(value)
    except json.JSONDecodeError:
        return True
    return False


def _empty_result(db_path: str, **overrides: Any) -> Dict[str, Any]:
    result = {
        "db_path": str(db_path),
        "missing_db": False,
        "missing_table": False,
        "available_columns": [],
        "database_rows_scanned": 0,
        "malformed_raw_data_count": 0,
        "log_lines_scanned": 0,
        "log_missing": False,
        "errors": [],
        "limit": None,
        "since_id": None,
        "include_success": False,
        "feedback_records": [],
        "feedback_records_written": 0,
        "label_distribution": {},
    }
    result.update(overrides)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
