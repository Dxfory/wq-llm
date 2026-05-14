"""CLI for planning settings-only evolution variants from quality feedback."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "generation_two" / "core"
DEFAULT_DB_PATH = str(ROOT / "generation_two_backtests.db")
DEFAULT_QUALITY_PATH = str(ROOT / "generation_two" / "memory" / "ra_quality_scores.jsonl")
DEFAULT_FEEDBACK_PATH = str(ROOT / "generation_two" / "memory" / "failure_feedback.jsonl")
DEFAULT_ELITE_PATH = str(ROOT / "generation_two" / "memory" / "elite_seed_pool.jsonl")
DEFAULT_OUT_PATH = str(ROOT / "generation_two" / "memory" / "settings_evolution_plan.jsonl")
RESULT_TABLE = "backtest_results"

KNOWN_COLUMNS = (
    "id",
    "alpha_id",
    "template",
    "expression",
    "alpha_expression",
    "neutralization",
    "decay",
    "truncation",
    "pasteurization",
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


_settings = _load_sidecar_module("settings_evolution")


def plan_settings_evolution(
    db_path: str | Path = DEFAULT_DB_PATH,
    *,
    quality_path: str | Path = DEFAULT_QUALITY_PATH,
    feedback_path: str | Path = DEFAULT_FEEDBACK_PATH,
    elite_pool_path: str | Path = DEFAULT_ELITE_PATH,
    limit: Optional[int] = 300,
    max_variants_per_alpha: int = 4,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    quality_records, quality_stats = _settings.load_jsonl_records(quality_path)
    feedback_records, feedback_stats = _settings.load_jsonl_records(feedback_path)
    elite_records, elite_stats = _settings.load_jsonl_records(elite_pool_path)
    db_rows, db_stats = _read_db_rows(db_path, limit=limit)

    plans, plan_stats = _settings.plan_settings_variants(
        quality_records,
        feedback_records=feedback_records,
        db_rows=db_rows,
        elite_records=elite_records,
        max_variants_per_alpha=max_variants_per_alpha,
        seed=seed,
        limit=limit,
    )
    result = {
        "db_path": str(db_path),
        "quality_path": str(quality_path),
        "feedback_path": str(feedback_path),
        "elite_pool_path": str(elite_pool_path),
        "limit": limit,
        "max_variants_per_alpha": max_variants_per_alpha,
        "seed": seed,
        "quality_stats": quality_stats,
        "feedback_stats": feedback_stats,
        "elite_stats": elite_stats,
        "db_stats": db_stats,
        "plans": plans,
    }
    result.update(plan_stats)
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
    parser = argparse.ArgumentParser(description="Plan settings-only evolution variants from RA quality scores.")
    parser.add_argument("--db", default=DEFAULT_DB_PATH, help="Path to repo-root generation_two_backtests.db")
    parser.add_argument("--quality", default=DEFAULT_QUALITY_PATH, help="RA quality scores JSONL path")
    parser.add_argument("--feedback", default=DEFAULT_FEEDBACK_PATH, help="Failure feedback JSONL path")
    parser.add_argument("--elite-pool", default=DEFAULT_ELITE_PATH, help="Elite seed pool JSONL path")
    parser.add_argument("--out", default=DEFAULT_OUT_PATH, help="Output settings evolution JSONL path")
    parser.add_argument("--limit", type=int, default=300, help="Maximum quality/DB records to consider")
    parser.add_argument("--max-variants-per-alpha", type=int, default=4, help="Maximum variants per alpha")
    parser.add_argument("--seed", type=int, default=None, help="Optional deterministic seed")
    parser.add_argument("--json", action="store_true", help="Print machine-readable summary")
    args = parser.parse_args(argv)

    result = plan_settings_evolution(
        args.db,
        quality_path=args.quality,
        feedback_path=args.feedback,
        elite_pool_path=args.elite_pool,
        limit=args.limit,
        max_variants_per_alpha=args.max_variants_per_alpha,
        seed=args.seed,
    )
    out_path = write_jsonl(args.out, result["plans"])
    result["out_path"] = str(out_path)

    printable = dict(result)
    printable.pop("plans", None)
    if args.json:
        print(json.dumps(printable, indent=2, sort_keys=True))
    else:
        print(format_summary(printable))
    return 0


def format_summary(result: Dict[str, Any]) -> str:
    lines = [
        "Settings Evolution Plan Summary",
        f"DB: {result.get('db_path')}",
        f"Input quality records read: {result.get('quality_stats', {}).get('records_read', 0)}",
        f"Feedback records read: {result.get('feedback_stats', {}).get('records_read', 0)}",
        f"DB rows read: {result.get('db_stats', {}).get('rows_read', 0)}",
        f"Settings plans written: {result.get('settings_plans_written', 0)}",
        f"Priority distribution: {result.get('priority_distribution', {})}",
        f"Out: {result.get('out_path')}",
    ]
    for name in ("quality_stats", "feedback_stats", "elite_stats"):
        stats = result.get(name, {})
        if stats.get("missing_file"):
            lines.append(f"Status: {name} missing")
        if stats.get("malformed_lines"):
            lines.append(f"Status: {name} skipped {stats['malformed_lines']} malformed line(s)")
    db_stats = result.get("db_stats", {})
    if db_stats.get("missing_db"):
        lines.append("Status: database missing; planned from sidecar inputs only")
    if db_stats.get("missing_table"):
        lines.append("Status: backtest_results table missing")
    if db_stats.get("errors"):
        lines.append(f"Errors: {len(db_stats['errors'])} DB issue(s)")
    return "\n".join(lines)


def _read_db_rows(db_path: str | Path, *, limit: Optional[int]) -> Tuple[Dict[Tuple[str, str], Dict[str, Any]], Dict[str, Any]]:
    db_path = str(db_path)
    stats = {
        "missing_db": False,
        "missing_table": False,
        "available_columns": [],
        "rows_read": 0,
        "errors": [],
    }
    if not Path(db_path).exists():
        stats["missing_db"] = True
        return {}, stats
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
    except sqlite3.Error as exc:
        stats["errors"].append(f"open_failed: {exc}")
        return {}, stats
    try:
        if not _table_exists(conn):
            stats["missing_table"] = True
            return {}, stats
        columns = _table_columns(conn)
        stats["available_columns"] = columns
        rows = _read_rows(conn, columns, limit=limit)
        stats["rows_read"] = len(rows)
        indexed: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for row in rows:
            for key in _settings.record_keys(row):
                indexed[key] = row
        return indexed, stats
    except sqlite3.Error as exc:
        stats["errors"].append(f"read_failed: {exc}")
        return {}, stats
    finally:
        conn.close()


def _table_exists(conn: sqlite3.Connection) -> bool:
    row = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
        (RESULT_TABLE,),
    ).fetchone()
    return row is not None


def _table_columns(conn: sqlite3.Connection) -> List[str]:
    return [row["name"] for row in conn.execute(f"PRAGMA table_info({RESULT_TABLE})")]


def _read_rows(conn: sqlite3.Connection, columns: List[str], *, limit: Optional[int]) -> List[Dict[str, Any]]:
    selected = [column for column in KNOWN_COLUMNS if column in columns]
    if not selected:
        selected = [columns[0]] if columns else []
    if not selected:
        return []
    quoted = ", ".join(f'"{column}"' for column in selected)
    sql = f"SELECT {quoted} FROM {RESULT_TABLE}"
    params: List[Any] = []
    if "id" in columns:
        sql += ' ORDER BY "id" DESC'
    if limit is not None and limit > 0:
        sql += " LIMIT ?"
        params.append(int(limit))
    return [dict(row) for row in conn.execute(sql, params).fetchall()]


if __name__ == "__main__":
    raise SystemExit(main())
