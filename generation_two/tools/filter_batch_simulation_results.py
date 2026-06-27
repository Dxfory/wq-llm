"""Filter Step 17 simulation result JSONL files into strict and relaxed shortlists."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[2]
DEFAULTS = {
    "results": [ROOT / "generation_two" / "memory" / "batch_simulation_results.jsonl"],
    "csv_out": ROOT / "generation_two" / "reports" / "batch_simulation_shortlist.csv",
    "md_out": ROOT / "generation_two" / "reports" / "batch_simulation_shortlist.md",
}

CSV_FIELDS = [
    "candidate_id",
    "queue_id",
    "alpha_id",
    "strict_pass",
    "relaxed_pass",
    "sharpe",
    "fitness",
    "returns",
    "turnover",
    "drawdown",
    "margin",
    "expression_family",
    "parameter_signature",
    "expression",
]


def safe_read_jsonl(path: str | Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    path = Path(path)
    status = {"path": str(path), "status": "unknown", "record_count": 0, "malformed_lines": 0, "skipped_lines": 0}
    if not path.exists():
        status["status"] = "missing"
        return [], status
    text = path.read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        status["status"] = "empty"
        return [], status
    records: List[Dict[str, Any]] = []
    malformed = 0
    for line in text.splitlines():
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
        records.append(item)
    status["status"] = "ok"
    status["record_count"] = len(records)
    status["malformed_lines"] = malformed
    status["skipped_lines"] = malformed
    return records, status


def filter_batch_simulation_results(
    *,
    result_paths: Sequence[str | Path],
    seed: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    input_status: Dict[str, Dict[str, Any]] = {}
    records: List[Dict[str, Any]] = []
    for path in result_paths:
        loaded, status = safe_read_jsonl(path)
        input_status[str(path)] = status
        records.extend(loaded)

    shortlisted: List[Dict[str, Any]] = []
    for record in records:
        row = _shortlist_row(record)
        if row["strict_pass"] or row["relaxed_pass"]:
            shortlisted.append(row)

    shortlisted.sort(
        key=lambda row: (
            not row["strict_pass"],
            -_number(row.get("fitness")),
            -_number(row.get("sharpe")),
            _number(row.get("turnover"), default=999999),
            _number(row.get("drawdown"), default=999999),
            str(row.get("candidate_id") or ""),
        )
    )
    summary = {
        "generated_at": generated_at(seed),
        "total_records_read": len(records),
        "shortlist_count": len(shortlisted),
        "strict_count": sum(1 for row in shortlisted if row["strict_pass"]),
        "relaxed_only_count": sum(1 for row in shortlisted if row["relaxed_pass"] and not row["strict_pass"]),
        "input_file_status": input_status,
        "auto_submit_allowed": False,
        "submitted_alpha": False,
        "warning": "Filter reads result JSONL sidecars and writes CSV/Markdown only; no WorldQuant API, Submit Alpha, database, or runtime generation action was performed.",
    }
    return shortlisted, summary


def render_markdown_shortlist(rows: Sequence[Dict[str, Any]], summary: Dict[str, Any]) -> str:
    lines = [
        "# Batch Simulation Shortlist",
        "",
        "## Counts",
        "",
        f"- total_records_read: {summary.get('total_records_read', 0)}",
        f"- shortlist_count: {summary.get('shortlist_count', 0)}",
        f"- strict_count: {summary.get('strict_count', 0)}",
        f"- relaxed_only_count: {summary.get('relaxed_only_count', 0)}",
        "",
        "## Thresholds",
        "",
        "- strict: Sharpe >= 0.8, Fitness >= 0.15, Returns >= 0.06, Turnover <= 1.5, Drawdown <= 0.25, Margin > 0",
        "- relaxed: Sharpe >= 0.7, Fitness >= 0.10, Returns >= 0.04, Turnover <= 1.8, Drawdown <= 0.30, Margin > 0",
        "",
        "## Top Rows",
        "",
    ]
    if not rows:
        lines.append("- None.")
    for row in rows[:50]:
        lines.append(
            f"- {row.get('candidate_id') or row.get('queue_id')}: "
            f"strict={str(row.get('strict_pass')).lower()}, relaxed={str(row.get('relaxed_pass')).lower()}, "
            f"fitness={row.get('fitness')}, sharpe={row.get('sharpe')}, turnover={row.get('turnover')}, "
            f"drawdown={row.get('drawdown')} - `{row.get('expression')}`"
        )
    lines.extend(["", "## Safety", "", "- auto_submit_allowed: false", "- Submit Alpha: disabled", ""])
    return "\n".join(lines)


def write_csv(path: str | Path, rows: Sequence[Dict[str, Any]]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    try:
        _write_csv_file(tmp_path, rows)
        os.replace(tmp_path, out_path)
    except PermissionError:
        _write_csv_file(out_path, rows)
    return out_path


def write_text(path: str | Path, text: str) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    try:
        tmp_path.write_text(text, encoding="utf-8", newline="\n")
        os.replace(tmp_path, out_path)
    except PermissionError:
        out_path.write_text(text, encoding="utf-8", newline="\n")
    return out_path


def _write_csv_file(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in CSV_FIELDS})


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Filter Step 17 batch simulation results into shortlists.")
    parser.add_argument("--results", nargs="+", default=[str(path) for path in DEFAULTS["results"]])
    parser.add_argument("--csv-out", default=str(DEFAULTS["csv_out"]))
    parser.add_argument("--md-out", default=str(DEFAULTS["md_out"]))
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)

    rows, summary = filter_batch_simulation_results(result_paths=args.results, seed=args.seed)
    write_csv(args.csv_out, rows)
    write_text(args.md_out, render_markdown_shortlist(rows, summary))
    print(f"Batch simulation shortlist CSV written: {args.csv_out}")
    print(f"Batch simulation shortlist Markdown written: {args.md_out}")
    print(f"Shortlist count: {summary['shortlist_count']}")
    print(f"Strict count: {summary['strict_count']}")
    print("WorldQuant API calls: none")
    print("Auto submit allowed: false")
    return 0


def generated_at(seed: Optional[int]) -> str:
    if seed is not None:
        return "1970-01-01T00:00:00+00:00"
    return datetime.now(timezone.utc).isoformat()


def _shortlist_row(record: Dict[str, Any]) -> Dict[str, Any]:
    sharpe = _metric(record, "sharpe")
    fitness = _metric(record, "fitness")
    returns = _metric(record, "returns")
    turnover = _metric(record, "turnover")
    drawdown = _metric(record, "drawdown")
    margin = _metric(record, "margin")
    strict = (
        sharpe >= 0.8
        and fitness >= 0.15
        and returns >= 0.06
        and turnover <= 1.5
        and drawdown <= 0.25
        and margin > 0
    )
    relaxed = (
        sharpe >= 0.7
        and fitness >= 0.10
        and returns >= 0.04
        and turnover <= 1.8
        and drawdown <= 0.30
        and margin > 0
    )
    return {
        "candidate_id": record.get("candidate_id") or "",
        "queue_id": record.get("queue_id") or "",
        "alpha_id": record.get("alpha_id") or "",
        "strict_pass": strict,
        "relaxed_pass": relaxed,
        "sharpe": sharpe,
        "fitness": fitness,
        "returns": returns,
        "turnover": turnover,
        "drawdown": drawdown,
        "margin": margin,
        "expression_family": record.get("expression_family") or "",
        "parameter_signature": record.get("parameter_signature") or "",
        "expression": record.get("expression") or "",
    }


def _metric(record: Dict[str, Any], key: str) -> float:
    value = record.get(key)
    if value is None and key == "returns":
        value = record.get("return")
    return _number(value)


def _number(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


if __name__ == "__main__":
    raise SystemExit(main())
