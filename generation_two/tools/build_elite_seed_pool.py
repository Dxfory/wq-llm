"""Build an analysis-only elite seed pool from historical backtest results."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "generation_two" / "core"


def _load_sidecar_module(name: str):
    path = CORE_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_seed_family = _load_sidecar_module("seed_family")
deduplicate_seed_records = _seed_family.deduplicate_seed_records
is_seed_candidate = _seed_family.is_seed_candidate
make_family_record = _seed_family.make_family_record
make_seed_record = _seed_family.make_seed_record
safe_json_loads = _seed_family.safe_json_loads


DEFAULT_DB_PATH = str(ROOT / "generation_two_backtests.db")
DEFAULT_OUT_PATH = str(ROOT / "generation_two" / "memory" / "elite_seed_pool.jsonl")
DEFAULT_FAMILY_OUT_PATH = str(ROOT / "generation_two" / "memory" / "family_memory.jsonl")
RESULT_TABLE = "backtest_results"

KNOWN_COLUMNS = (
    "id",
    "alpha_id",
    "expression",
    "template",
    "alpha_expression",
    "sharpe",
    "fitness",
    "returns",
    "turnover",
    "drawdown",
    "margin",
    "long_count",
    "short_count",
    "quality_tag",
    "status",
    "region",
    "neutralization",
    "test_period",
    "truncation",
    "created_at",
    "completed_at",
    "timestamp",
    "raw_data",
)


def build_elite_seed_pool(
    db_path: str | Path = DEFAULT_DB_PATH,
    *,
    min_sharpe: float = 0.4,
    min_fitness: Optional[float] = 0.5,
    limit: Optional[int] = None,
    since_id: Optional[int] = None,
    dedup: bool = True,
) -> Dict[str, Any]:
    db_path = str(db_path)
    if not Path(db_path).exists():
        return _empty_result(db_path, missing_db=True, min_sharpe=min_sharpe, min_fitness=min_fitness)

    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
    except sqlite3.Error as exc:
        result = _empty_result(db_path, min_sharpe=min_sharpe, min_fitness=min_fitness)
        result["errors"].append(f"open_failed: {exc}")
        return result

    try:
        if not _table_exists(conn):
            return _empty_result(
                db_path,
                missing_table=True,
                min_sharpe=min_sharpe,
                min_fitness=min_fitness,
            )
        columns = _table_columns(conn)
        rows = _read_rows(conn, columns, limit=limit, since_id=since_id)
        return _build_from_rows(
            rows,
            db_path=db_path,
            available_columns=columns,
            min_sharpe=min_sharpe,
            min_fitness=min_fitness,
            limit=limit,
            since_id=since_id,
            dedup=dedup,
        )
    except sqlite3.Error as exc:
        result = _empty_result(db_path, min_sharpe=min_sharpe, min_fitness=min_fitness)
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
    parser = argparse.ArgumentParser(description="Build a deduplicated elite seed pool from backtest_results.")
    parser.add_argument("--db", default=DEFAULT_DB_PATH, help="Path to repo-root generation_two_backtests.db")
    parser.add_argument("--out", default=DEFAULT_OUT_PATH, help="Elite seed JSONL output path")
    parser.add_argument("--family-out", default=DEFAULT_FAMILY_OUT_PATH, help="Family memory JSONL output path")
    parser.add_argument("--min-sharpe", type=float, default=0.4, help="Bootstrap Sharpe threshold")
    parser.add_argument("--min-fitness", type=float, default=0.5, help="Fitness threshold")
    parser.add_argument("--limit", type=int, default=None, help="Maximum source rows to scan")
    parser.add_argument("--since-id", type=int, default=None, help="Only scan rows with id greater than this value")
    parser.add_argument("--dedup", default="true", help="Whether to deduplicate by structure family")
    parser.add_argument("--json", action="store_true", help="Print machine-readable summary")
    args = parser.parse_args(argv)

    result = build_elite_seed_pool(
        args.db,
        min_sharpe=args.min_sharpe,
        min_fitness=args.min_fitness,
        limit=args.limit,
        since_id=args.since_id,
        dedup=_parse_bool(args.dedup),
    )

    seed_path = write_jsonl(args.out, result["seed_records"])
    family_path = write_jsonl(args.family_out, result["family_records"])
    result["out_path"] = str(seed_path)
    result["family_out_path"] = str(family_path)

    if args.json:
        printable = dict(result)
        printable.pop("seed_records", None)
        printable.pop("family_records", None)
        print(json.dumps(printable, indent=2, sort_keys=True))
    else:
        print(format_summary(result))
    return 0


def format_summary(result: Dict[str, Any]) -> str:
    lines = [
        "Elite Seed Pool Summary",
        f"DB: {result.get('db_path')}",
        f"Rows scanned: {result.get('source_rows', 0)}",
        f"Candidates selected: {result.get('candidate_count', 0)}",
        f"Seed records written: {result.get('seed_records_written', 0)}",
        f"Family records written: {result.get('family_records_written', 0)}",
        f"Duplicates skipped: {result.get('duplicates_skipped', 0)}",
    ]
    if result.get("missing_db"):
        lines.append("Status: database missing; wrote empty sidecar files")
    if result.get("missing_table"):
        lines.append("Status: backtest_results table missing; wrote empty sidecar files")
    if result.get("errors"):
        lines.append(f"Errors: {len(result['errors'])} non-fatal issue(s)")
    lines.append(f"Elite out: {result.get('out_path')}")
    lines.append(f"Family out: {result.get('family_out_path')}")
    return "\n".join(lines)


def _build_from_rows(
    rows: List[Dict[str, Any]],
    *,
    db_path: str,
    available_columns: List[str],
    min_sharpe: float,
    min_fitness: Optional[float],
    limit: Optional[int],
    since_id: Optional[int],
    dedup: bool,
) -> Dict[str, Any]:
    candidates = []
    malformed_raw_data = 0
    for row in rows:
        normalized = _normalize_row(row)
        if row.get("raw_data") and not safe_json_loads(row.get("raw_data")):
            malformed_raw_data += 1
        if is_seed_candidate(normalized, min_sharpe=min_sharpe, min_fitness=min_fitness):
            candidates.append(make_seed_record(normalized))

    if dedup:
        seed_records, family_records, duplicates_skipped = deduplicate_seed_records(candidates)
    else:
        seed_records = sorted(candidates, key=lambda record: (record.get("quality_score") or 0, record.get("sharpe") or 0), reverse=True)
        family_records = [
            make_family_record(record["structure_family_key"], [record], record)
            for record in seed_records
        ]
        duplicates_skipped = 0

    result = _empty_result(
        db_path,
        min_sharpe=min_sharpe,
        min_fitness=min_fitness,
        limit=limit,
        since_id=since_id,
        dedup=dedup,
    )
    result.update(
        {
            "available_columns": available_columns,
            "source_rows": len(rows),
            "candidate_count": len(candidates),
            "seed_records": seed_records,
            "family_records": family_records,
            "seed_records_written": len(seed_records),
            "family_records_written": len(family_records),
            "duplicates_skipped": duplicates_skipped,
            "malformed_raw_data_count": malformed_raw_data,
        }
    )
    return result


def _normalize_row(row: Dict[str, Any]) -> Dict[str, Any]:
    normalized = dict(row)
    raw = safe_json_loads(row.get("raw_data"))
    for key in ("long_count", "short_count", "quality_tag"):
        if normalized.get(key) in (None, "") and key in raw:
            normalized[key] = raw.get(key)
    metrics = raw.get("metrics") if isinstance(raw.get("metrics"), dict) else {}
    for key in ("sharpe", "fitness", "returns", "turnover", "drawdown", "margin"):
        if normalized.get(key) in (None, "") and key in metrics:
            normalized[key] = metrics.get(key)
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


def _empty_result(db_path: str, **overrides: Any) -> Dict[str, Any]:
    result = {
        "db_path": str(db_path),
        "source_table": RESULT_TABLE,
        "missing_db": False,
        "missing_table": False,
        "available_columns": [],
        "errors": [],
        "min_sharpe": 0.4,
        "min_fitness": 0.5,
        "limit": None,
        "since_id": None,
        "dedup": True,
        "source_rows": 0,
        "candidate_count": 0,
        "seed_records": [],
        "family_records": [],
        "seed_records_written": 0,
        "family_records_written": 0,
        "duplicates_skipped": 0,
        "malformed_raw_data_count": 0,
    }
    result.update(overrides)
    return result


def _parse_bool(value: Any) -> bool:
    return str(value).strip().lower() not in {"0", "false", "no", "off"}


if __name__ == "__main__":
    raise SystemExit(main())
