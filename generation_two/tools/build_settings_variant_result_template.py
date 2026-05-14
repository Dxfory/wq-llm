"""Build manual result-entry templates for settings variant experiments."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[2]
DEFAULTS = {
    "queue": ROOT / "generation_two" / "memory" / "settings_variant_manual_sim_queue.jsonl",
    "quality": ROOT / "generation_two" / "memory" / "ra_quality_scores.jsonl",
    "out": ROOT / "generation_two" / "memory" / "settings_variant_result_template.jsonl",
    "example_out": ROOT / "generation_two" / "memory" / "settings_variant_results_filled.example.jsonl",
}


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
    skipped = 0
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            malformed += 1
            skipped += 1
            continue
        if not isinstance(item, dict):
            malformed += 1
            skipped += 1
            continue
        records.append(item)
    status["status"] = "ok"
    status["record_count"] = len(records)
    status["malformed_lines"] = malformed
    status["skipped_lines"] = skipped
    return records, status


def build_result_template(
    *,
    queue_path: str | Path,
    quality_path: str | Path,
    seed: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    queue_records, queue_status = safe_read_jsonl(queue_path)
    quality_records, quality_status = safe_read_jsonl(quality_path)
    quality_index = _index_quality_records(quality_records)
    created_at = generated_at(seed)
    rows: List[Dict[str, Any]] = []
    skipped = 0
    for record in sorted(queue_records, key=_queue_sort_key):
        expression = record.get("expression") or record.get("template")
        if not expression:
            skipped += 1
            continue
        baseline = quality_index.get(str(record.get("alpha_id") or "")) or {}
        rows.append(_template_row(record, baseline, created_at))
    example_rows = [_example_row(row) for row in rows]
    summary = {
        "created_at": created_at,
        "template_row_count": len(rows),
        "example_row_count": len(example_rows),
        "skipped_count": skipped,
        "input_file_status": {
            "queue": queue_status,
            "quality": quality_status,
        },
    }
    return rows, example_rows, summary


def write_jsonl(path: str | Path, records: Sequence[Dict[str, Any]]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_text("".join(json.dumps(record, sort_keys=True) + "\n" for record in records), encoding="utf-8", newline="\n")
    os.replace(tmp_path, out_path)
    return out_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build manual settings-variant result entry template.")
    parser.add_argument("--queue", default=str(DEFAULTS["queue"]))
    parser.add_argument("--quality", default=str(DEFAULTS["quality"]))
    parser.add_argument("--out", default=str(DEFAULTS["out"]))
    parser.add_argument("--example-out", default=str(DEFAULTS["example_out"]))
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)

    rows, example_rows, summary = build_result_template(queue_path=args.queue, quality_path=args.quality, seed=args.seed)
    write_jsonl(args.out, rows)
    write_jsonl(args.example_out, example_rows)
    print(f"Settings variant result template written: {args.out}")
    print(f"Settings variant filled example written: {args.example_out}")
    print(f"Template row count: {summary['template_row_count']}")
    print(f"Skipped count: {summary['skipped_count']}")
    return 0


def generated_at(seed: Optional[int]) -> str:
    if seed is not None:
        return "1970-01-01T00:00:00+00:00"
    return datetime.now(timezone.utc).isoformat()


def _template_row(record: Dict[str, Any], baseline: Dict[str, Any], created_at: str) -> Dict[str, Any]:
    expression = record.get("expression") or record.get("template")
    return {
        "queue_id": record.get("queue_id"),
        "alpha_id": record.get("alpha_id"),
        "source_run_plan_id": record.get("source_run_plan_id"),
        "expression": expression,
        "template": record.get("template") or expression,
        "current_settings": record.get("current_settings") if isinstance(record.get("current_settings"), dict) else {},
        "proposed_settings": record.get("proposed_settings") if isinstance(record.get("proposed_settings"), dict) else {},
        "baseline_quality_score": _number(record.get("quality_score"), baseline.get("quality_score")),
        "baseline_risk_score": _number(record.get("risk_score"), baseline.get("risk_score")),
        "baseline_sharpe": _number(baseline.get("sharpe")),
        "baseline_fitness": _number(baseline.get("fitness")),
        "baseline_returns": _number(baseline.get("returns")),
        "baseline_turnover": _number(baseline.get("turnover")),
        "variant_sharpe": None,
        "variant_fitness": None,
        "variant_returns": None,
        "variant_turnover": None,
        "variant_drawdown": None,
        "variant_margin": None,
        "variant_long_count": None,
        "variant_short_count": None,
        "variant_status": "pending_manual_entry",
        "manual_notes": "",
        "result_source": "manual",
        "created_at": created_at,
    }


def _example_row(row: Dict[str, Any]) -> Dict[str, Any]:
    # Intentionally leave result metrics empty; this is a fillable schema example, not fake evidence.
    return {**row, "manual_notes": "Fill variant_* metrics manually after an approved external simulation."}


def _index_quality_records(records: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    index: Dict[str, Dict[str, Any]] = {}
    for record in records:
        alpha_id = record.get("alpha_id")
        if alpha_id and str(alpha_id) not in index:
            index[str(alpha_id)] = record
    return index


def _queue_sort_key(record: Dict[str, Any]) -> Tuple[str, str]:
    return (str(record.get("queue_id") or ""), str(record.get("alpha_id") or ""))


def _number(*values: Any) -> Optional[float]:
    for value in values:
        if isinstance(value, bool) or value is None:
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return None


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
