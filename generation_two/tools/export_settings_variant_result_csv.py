"""Export settings variant result templates to a manual CSV entry sheet."""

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
    "out": ROOT / "generation_two" / "memory" / "settings_variant_result_entry.csv",
}

CSV_COLUMNS = [
    "queue_id",
    "alpha_id",
    "expression",
    "proposed_decay",
    "proposed_neutralization",
    "proposed_pasteurization",
    "proposed_truncation",
    "baseline_sharpe",
    "baseline_fitness",
    "baseline_returns",
    "baseline_turnover",
    "variant_sharpe",
    "variant_fitness",
    "variant_returns",
    "variant_turnover",
    "variant_drawdown",
    "variant_margin",
    "variant_long_count",
    "variant_short_count",
    "variant_status",
    "manual_notes",
]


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


def export_rows(template_path: str | Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    records, status = safe_read_jsonl(template_path)
    rows = [_csv_row(record) for record in records]
    summary = {
        "input_file_status": {"template": status},
        "exported_count": len(rows),
    }
    return rows, summary


def write_csv(path: str | Path, rows: Sequence[Dict[str, Any]]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: _csv_value(row.get(column)) for column in CSV_COLUMNS})
    os.replace(tmp_path, out_path)
    return out_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Export settings variant result template rows to CSV.")
    parser.add_argument("--template", default=str(DEFAULTS["template"]))
    parser.add_argument("--out", default=str(DEFAULTS["out"]))
    args = parser.parse_args(argv)

    rows, summary = export_rows(args.template)
    write_csv(args.out, rows)
    print(f"Settings variant result CSV written: {args.out}")
    print(f"Exported row count: {summary['exported_count']}")
    print(f"Template status: {summary['input_file_status']['template']['status']}")
    return 0


def _csv_row(record: Dict[str, Any]) -> Dict[str, Any]:
    proposed = record.get("proposed_settings") if isinstance(record.get("proposed_settings"), dict) else {}
    return {
        "queue_id": record.get("queue_id"),
        "alpha_id": record.get("alpha_id"),
        "expression": record.get("expression") or record.get("template"),
        "proposed_decay": proposed.get("decay"),
        "proposed_neutralization": proposed.get("neutralization"),
        "proposed_pasteurization": proposed.get("pasteurization"),
        "proposed_truncation": proposed.get("truncation"),
        "baseline_sharpe": record.get("baseline_sharpe"),
        "baseline_fitness": record.get("baseline_fitness"),
        "baseline_returns": record.get("baseline_returns"),
        "baseline_turnover": record.get("baseline_turnover"),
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
    }


def _csv_value(value: Any) -> str:
    if value is None:
        return ""
    return str(value)


if __name__ == "__main__":
    raise SystemExit(main())
