"""Append-safe sidecar alpha memory bank writer."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set

try:
    from .result_analyzer import analyze_backtest_results
except ImportError:  # Allows direct script-side loading without importing GUI-heavy package init.
    import importlib.util

    _RESULT_ANALYZER_PATH = Path(__file__).resolve().with_name("result_analyzer.py")
    _SPEC = importlib.util.spec_from_file_location("result_analyzer", _RESULT_ANALYZER_PATH)
    _MODULE = importlib.util.module_from_spec(_SPEC)
    _SPEC.loader.exec_module(_MODULE)
    analyze_backtest_results = _MODULE.analyze_backtest_results


DEFAULT_MEMORY_DIR = Path("generation_two/memory")
ALPHA_MEMORY_FILE = "alpha_memory_bank.jsonl"
BAD_PATTERNS_FILE = "bad_patterns.jsonl"


def quality_tag(sharpe: Optional[float]) -> str:
    if sharpe is None:
        return "unknown"
    if sharpe >= 1.0:
        return "elite"
    if sharpe > 0:
        return "promising"
    if sharpe <= -0.5:
        return "reverse_candidate"
    return "weak"


class AlphaMemoryBank:
    """Writes analyzed results into sidecar JSONL memory files."""

    def __init__(self, memory_dir: Path | str = DEFAULT_MEMORY_DIR):
        self.memory_dir = Path(memory_dir)
        self.memory_path = self.memory_dir / ALPHA_MEMORY_FILE
        self.bad_patterns_path = self.memory_dir / BAD_PATTERNS_FILE

    def update_from_db(self, db_path: Path | str = "generation_two_backtests.db") -> Dict[str, Any]:
        summary = analyze_backtest_results(db_path)
        return self.write_from_summary(summary, db_path=str(db_path))

    def write_from_summary(self, summary: Dict[str, Any], db_path: str = "") -> Dict[str, Any]:
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        records = [build_memory_record(record, db_path=db_path or summary.get("db_path", "")) for record in summary.get("records", [])]
        existing_alpha_keys = _read_existing_keys(self.memory_path, "alpha_key")
        added = _append_unique_jsonl(self.memory_path, records, "alpha_key", existing_alpha_keys)

        bad_patterns = build_bad_pattern_records(summary)
        existing_pattern_keys = _read_existing_pattern_keys(self.bad_patterns_path)
        bad_added = _append_unique_patterns(self.bad_patterns_path, bad_patterns, existing_pattern_keys)

        return {
            "memory_path": str(self.memory_path),
            "bad_patterns_path": str(self.bad_patterns_path),
            "records_seen": len(records),
            "records_added": added,
            "bad_patterns_seen": len(bad_patterns),
            "bad_patterns_added": bad_added,
        }


def build_memory_record(record: Dict[str, Any], db_path: str = "") -> Dict[str, Any]:
    metrics = record.get("metrics", {})
    sharpe = metrics.get("sharpe")
    tag = quality_tag(sharpe)
    return {
        "alpha_key": record.get("alpha_key"),
        "expression": record.get("expression") or "",
        "alpha_id": record.get("alpha_id"),
        "metrics": metrics,
        "features": record.get("features", {}),
        "labels": {
            "quality_tag": tag,
            "reverse_candidate": tag == "reverse_candidate",
        },
        "source": {
            "db_path": db_path,
            "source_type": "backtest_results",
        },
        "created_at": _utc_now(),
    }


def build_bad_pattern_records(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    scopes = (
        ("operator", "operator_stats"),
        ("field", "field_stats"),
        ("field_family", "field_family_stats"),
        ("lookback", "lookback_stats"),
        ("template_family", "template_family_stats"),
    )
    records = []
    now = _utc_now()
    for scope, key in scopes:
        for value, stats in (summary.get(key) or {}).items():
            count = int(stats.get("count") or 0)
            avg_sharpe = stats.get("avg_sharpe")
            if count >= 3 and avg_sharpe is not None and avg_sharpe < 0:
                records.append(
                    {
                        "pattern_scope": scope,
                        "pattern_value": str(value),
                        "count": count,
                        "avg_sharpe": avg_sharpe,
                        "best_sharpe": stats.get("best_sharpe"),
                        "negative_count": stats.get("negative_count", 0),
                        "last_seen_at": now,
                        "reason": "repeated_negative_pattern",
                    }
                )
    return records


def _append_unique_jsonl(path: Path, records: Iterable[Dict[str, Any]], key_name: str, existing_keys: Set[str]) -> int:
    added = 0
    with path.open("a", encoding="utf-8") as handle:
        for record in records:
            key = str(record.get(key_name) or "")
            if not key or key in existing_keys:
                continue
            handle.write(json.dumps(record, sort_keys=True) + "\n")
            existing_keys.add(key)
            added += 1
    return added


def _append_unique_patterns(path: Path, records: Iterable[Dict[str, Any]], existing_keys: Set[str]) -> int:
    added = 0
    with path.open("a", encoding="utf-8") as handle:
        for record in records:
            key = _pattern_key(record)
            if key in existing_keys:
                continue
            handle.write(json.dumps(record, sort_keys=True) + "\n")
            existing_keys.add(key)
            added += 1
    return added


def _read_existing_keys(path: Path, key_name: str) -> Set[str]:
    keys = set()
    if not path.exists():
        return keys
    for record in _iter_jsonl(path):
        key = record.get(key_name)
        if key:
            keys.add(str(key))
    return keys


def _read_existing_pattern_keys(path: Path) -> Set[str]:
    if not path.exists():
        return set()
    return {_pattern_key(record) for record in _iter_jsonl(path)}


def _iter_jsonl(path: Path):
    try:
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
                    yield record
    except OSError:
        return


def _pattern_key(record: Dict[str, Any]) -> str:
    return f"{record.get('pattern_scope', '')}:{record.get('pattern_value', '')}"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
