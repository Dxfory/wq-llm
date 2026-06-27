"""Normalize controlled simulation results for seed-quality comparison.

This sidecar imports results produced by run_controlled_simulation_queue.py and
writes a seed-quality result JSONL. It does not call WorldQuant APIs, submit
alphas, write databases, or modify runtime generation behavior.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[2]
DEFAULTS = {
    "controlled_results": ROOT / "generation_two" / "memory" / "controlled_simulation_results_selected.jsonl",
    "out": ROOT / "generation_two" / "memory" / "seed_quality_results_from_controlled.jsonl",
}

METRIC_FIELDS = (
    "sharpe",
    "fitness",
    "returns",
    "turnover",
    "drawdown",
    "margin",
    "long_count",
    "short_count",
)
CORE_METRIC_FIELDS = (
    "sharpe",
    "fitness",
    "returns",
    "turnover",
    "drawdown",
    "margin",
)
TIMEOUT_MARKERS = ("simulation_stale_timeout", "stale_timeout", "timeout")


def safe_read_jsonl(path: str | Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    path = Path(path)
    status = _base_status(path)
    if not path.exists():
        status["status"] = "missing"
        return [], status
    text = path.read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        status["status"] = "empty"
        return [], status
    records: List[Dict[str, Any]] = []
    malformed = 0
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            malformed += 1
            continue
        if not isinstance(item, dict):
            malformed += 1
            continue
        item.setdefault("_source_line_number", line_number)
        records.append(item)
    status["status"] = "ok"
    status["record_count"] = len(records)
    status["malformed_lines"] = malformed
    status["skipped_lines"] = malformed
    return records, status


def import_controlled_results(*, controlled_results_path: str | Path, seed: Optional[int] = None) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    records, status = safe_read_jsonl(controlled_results_path)
    created_at = generated_at(seed)
    normalized = [
        normalize_controlled_result(record, created_at=created_at, row_number=index)
        for index, record in enumerate(sorted(records, key=_row_sort_key), start=1)
    ]
    summary = {
        "generated_at": created_at,
        "input_file_status": {"controlled_results": status},
        "total_rows": len(records),
        "completed_count": sum(1 for item in normalized if item["result_status"] == "completed"),
        "timeout_count": sum(1 for item in normalized if item["result_status"] == "retry_later_once"),
        "insufficient_count": sum(1 for item in normalized if item["result_status"] == "insufficient"),
        "risk_warnings": [
            "Sidecar normalization only; no WorldQuant API, submission, database, or runtime generation action was performed.",
            "Timeout rows are retry_later_once evidence and their zero-valued timeout metrics are not treated as completed metrics.",
        ],
    }
    return normalized, summary


def normalize_controlled_result(record: Dict[str, Any], *, created_at: str, row_number: int) -> Dict[str, Any]:
    raw_summary = _raw_result_summary(record.get("raw_result_summary"))
    error_message = str(record.get("error_message") or "")
    simulation_status = str(record.get("simulation_status") or "")
    is_timeout = _is_timeout(record, raw_summary)
    is_completed = simulation_status == "simulation_succeeded" and not is_timeout and _has_core_metric(record)
    if is_completed:
        result_status = "completed"
        metrics = _metrics(record)
        retry_recommendation = "none"
        retry_limit = 0
    elif is_timeout:
        result_status = "retry_later_once"
        metrics = {field: None for field in METRIC_FIELDS}
        retry_recommendation = "retry_once"
        retry_limit = 1
    else:
        result_status = "insufficient"
        metrics = _metrics(record)
        retry_recommendation = "manual_review"
        retry_limit = 0

    return {
        "intake_id": f"controlled_seed_quality_result_{row_number:04d}",
        "created_at": created_at,
        "safe_queue_id": _text(record.get("safe_queue_id")),
        "queue_id": _text(record.get("queue_id")),
        "source_alpha_id": _text(record.get("source_alpha_id")),
        "expression": _text(record.get("expression")),
        "alpha_id": _text(record.get("alpha_id")),
        "simulation_status": simulation_status,
        "result_status": result_status,
        "is_completed": is_completed,
        "metrics": metrics,
        "error_message": error_message,
        "raw_result_summary": raw_summary,
        "retry_recommendation": retry_recommendation,
        "retry_limit": retry_limit,
        "submitted_alpha": bool(record.get("submitted_alpha")) if isinstance(record.get("submitted_alpha"), bool) else False,
        "auto_submit_allowed": bool(record.get("auto_submit_allowed")) if isinstance(record.get("auto_submit_allowed"), bool) else False,
    }


def write_jsonl(path: str | Path, records: Sequence[Dict[str, Any]]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_text("".join(json.dumps(record, sort_keys=True) + "\n" for record in records), encoding="utf-8")
    os.replace(tmp_path, out_path)
    return out_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Import controlled simulation results into normalized seed-quality result JSONL.")
    parser.add_argument("--controlled-results", default=str(DEFAULTS["controlled_results"]))
    parser.add_argument("--out", default=str(DEFAULTS["out"]))
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)

    records, summary = import_controlled_results(controlled_results_path=args.controlled_results, seed=args.seed)
    write_jsonl(args.out, records)
    print(f"Controlled seed-quality results written: {args.out}")
    print(f"Total rows: {summary['total_rows']}")
    print(f"Completed rows: {summary['completed_count']}")
    print(f"Timeout rows: {summary['timeout_count']}")
    return 0


def generated_at(seed: Optional[int]) -> str:
    if seed is not None:
        return "1970-01-01T00:00:00+00:00"
    return datetime.now(timezone.utc).isoformat()


def _is_timeout(record: Dict[str, Any], raw_summary: Dict[str, Any]) -> bool:
    text = " ".join(
        str(value or "").lower()
        for value in (
            record.get("error_message"),
            record.get("simulation_status"),
            raw_summary.get("error_classification"),
        )
    )
    return any(marker in text for marker in TIMEOUT_MARKERS)


def _has_core_metric(record: Dict[str, Any]) -> bool:
    return any(_number(record.get(field)) is not None for field in CORE_METRIC_FIELDS)


def _metrics(record: Dict[str, Any]) -> Dict[str, Optional[float]]:
    return {field: _number(record.get(field)) for field in METRIC_FIELDS}


def _raw_result_summary(value: Any) -> Dict[str, Any]:
    if isinstance(value, dict):
        return dict(value)
    if value is None or value == "":
        return {}
    return {"raw_value": str(value)}


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _text(value: Any) -> str:
    if value is None:
        return ""
    return str(value)


def _row_sort_key(record: Dict[str, Any]) -> Tuple[str, str]:
    return (str(record.get("safe_queue_id") or ""), str(record.get("queue_id") or ""))


def _base_status(path: Path) -> Dict[str, Any]:
    return {
        "path": str(path),
        "status": "unknown",
        "record_count": 0,
        "malformed_lines": 0,
        "skipped_lines": 0,
    }


if __name__ == "__main__":
    raise SystemExit(main())
