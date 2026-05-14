"""Import manually filled settings variant CSV results back into JSONL."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[2]
DEFAULTS = {
    "template": ROOT / "generation_two" / "memory" / "settings_variant_result_template.jsonl",
    "csv": ROOT / "generation_two" / "memory" / "settings_variant_result_entry.csv",
    "out": ROOT / "generation_two" / "memory" / "settings_variant_results_filled.jsonl",
}

NUMERIC_FIELDS = [
    "variant_sharpe",
    "variant_fitness",
    "variant_returns",
    "variant_turnover",
    "variant_drawdown",
    "variant_margin",
    "variant_long_count",
    "variant_short_count",
]
UPDATE_FIELDS = [*NUMERIC_FIELDS, "variant_status", "manual_notes"]


def safe_read_jsonl(path: str | Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    source = Path(path)
    status = {
        "path": str(source),
        "status": "unknown",
        "record_count": 0,
        "malformed_lines": 0,
        "skipped_lines": 0,
    }
    if not source.exists():
        status["status"] = "missing"
        return [], status
    text = source.read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        status["status"] = "empty"
        return [], status

    records: List[Dict[str, Any]] = []
    malformed = 0
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            malformed += 1
            continue
        if not isinstance(payload, dict):
            malformed += 1
            continue
        records.append(payload)

    status["status"] = "ok"
    status["record_count"] = len(records)
    status["malformed_lines"] = malformed
    status["skipped_lines"] = malformed
    return records, status


def safe_read_csv(path: str | Path) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    source = Path(path)
    status = {
        "path": str(source),
        "status": "unknown",
        "record_count": 0,
        "malformed_lines": 0,
        "skipped_lines": 0,
    }
    if not source.exists():
        status["status"] = "missing"
        return [], status
    text = source.read_text(encoding="utf-8-sig", errors="replace")
    if not text.strip():
        status["status"] = "empty"
        return [], status
    try:
        reader = csv.DictReader(text.splitlines())
        rows = [dict(row) for row in reader if row and (row.get("queue_id") or "").strip()]
    except csv.Error:
        status["status"] = "malformed"
        status["malformed_lines"] = 1
        status["skipped_lines"] = 1
        return [], status
    status["status"] = "ok"
    status["record_count"] = len(rows)
    return rows, status


def import_results(*, template_path: str | Path, csv_path: str | Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    template_records, template_status = safe_read_jsonl(template_path)
    csv_rows, csv_status = safe_read_csv(csv_path)
    csv_by_queue_id = _index_csv_rows(csv_rows)

    output_records: List[Dict[str, Any]] = []
    updated_count = 0
    unmatched_csv_count = 0
    matched_queue_ids = set()

    for record in template_records:
        queue_id = str(record.get("queue_id") or "")
        csv_row = csv_by_queue_id.get(queue_id)
        if csv_row is None:
            output_records.append(dict(record))
            continue
        matched_queue_ids.add(queue_id)
        updated = _apply_csv_update(record, csv_row)
        output_records.append(updated)
        updated_count += 1

    for queue_id in csv_by_queue_id:
        if queue_id not in matched_queue_ids:
            unmatched_csv_count += 1

    summary = {
        "input_file_status": {"template": template_status, "csv": csv_status},
        "template_row_count": len(template_records),
        "csv_row_count": len(csv_rows),
        "updated_count": updated_count,
        "unmatched_csv_count": unmatched_csv_count,
        "output_row_count": len(output_records),
    }
    return output_records, summary


def write_jsonl(path: str | Path, records: Sequence[Dict[str, Any]]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_text("".join(json.dumps(record, sort_keys=True) + "\n" for record in records), encoding="utf-8", newline="\n")
    os.replace(tmp_path, out_path)
    return out_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Import manually filled settings variant CSV results into JSONL.")
    parser.add_argument("--template", default=str(DEFAULTS["template"]))
    parser.add_argument("--csv", default=str(DEFAULTS["csv"]))
    parser.add_argument("--out", default=str(DEFAULTS["out"]))
    args = parser.parse_args(argv)

    rows, summary = import_results(template_path=args.template, csv_path=args.csv)
    write_jsonl(args.out, rows)
    print(f"Settings variant filled results written: {args.out}")
    print(f"Updated row count: {summary['updated_count']}")
    print(f"Unmatched CSV row count: {summary['unmatched_csv_count']}")
    return 0


def _index_csv_rows(rows: Sequence[Dict[str, str]]) -> Dict[str, Dict[str, str]]:
    indexed: Dict[str, Dict[str, str]] = {}
    for row in rows:
        queue_id = (row.get("queue_id") or "").strip()
        if queue_id and queue_id not in indexed:
            indexed[queue_id] = row
    return indexed


def _apply_csv_update(record: Dict[str, Any], csv_row: Dict[str, str]) -> Dict[str, Any]:
    updated = dict(record)
    any_metric_filled = False
    for field in NUMERIC_FIELDS:
        value = _parse_number(csv_row.get(field))
        updated[field] = value
        if value is not None:
            any_metric_filled = True

    explicit_status = (csv_row.get("variant_status") or "").strip()
    if any_metric_filled and explicit_status in {"", "pending_manual_entry"}:
        updated["variant_status"] = "completed"
    elif explicit_status:
        updated["variant_status"] = explicit_status
    else:
        updated["variant_status"] = "pending_manual_entry"

    updated["manual_notes"] = csv_row.get("manual_notes") or ""
    return updated


def _parse_number(value: Any) -> Optional[float | int]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        number = float(text)
    except ValueError:
        return None
    if text.isdigit() or (text.startswith("-") and text[1:].isdigit()):
        return int(number)
    return number


if __name__ == "__main__":
    raise SystemExit(main())
