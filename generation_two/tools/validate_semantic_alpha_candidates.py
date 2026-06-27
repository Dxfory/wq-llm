"""Validate alpha candidate semantics into sidecar memory/report files only."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from typing import Any, Sequence


ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "generation_two" / "core"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from semantic_alpha_validator import validate_semantic_candidate


DEFAULTS = {
    "candidates": ROOT / "generation_two" / "memory" / "seed_quality_improvement_plan.jsonl",
    "out": ROOT / "generation_two" / "memory" / "semantic_alpha_validation_results.jsonl",
    "summary_out": ROOT / "generation_two" / "reports" / "semantic_alpha_validation_summary.md",
}


def safe_read_jsonl(path: str | Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    path = Path(path)
    status: dict[str, Any] = {"path": str(path), "status": "missing", "record_count": 0, "malformed_lines": 0, "skipped_lines": 0}
    if not path.exists():
        return [], status
    text = path.read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        status["status"] = "empty"
        return [], status

    records: list[dict[str, Any]] = []
    malformed = 0
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            malformed += 1
            continue
        if not isinstance(value, dict):
            malformed += 1
            continue
        records.append(value)

    status["status"] = "ok"
    status["record_count"] = len(records)
    status["malformed_lines"] = malformed
    status["skipped_lines"] = malformed
    return records, status


def validate_semantic_alpha_candidates(
    *,
    candidates_path: str | Path,
    seed: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records, input_status = safe_read_jsonl(candidates_path)
    generated = generated_at(seed)
    rows: list[dict[str, Any]] = []

    for index, record in enumerate(records, start=1):
        row = validate_semantic_candidate(record)
        row["record_index"] = index
        row["generated_at"] = generated
        rows.append(row)

    summary = build_summary(rows=rows, input_status=input_status, seed=seed)
    return rows, summary


def build_summary(
    *,
    rows: Sequence[dict[str, Any]],
    input_status: dict[str, Any],
    seed: int | None,
) -> dict[str, Any]:
    status_distribution = Counter(str(row.get("status") or "unknown") for row in rows)
    reason_distribution = Counter(reason for row in rows for reason in row.get("reasons", []))
    warning_distribution = Counter(warning for row in rows for warning in row.get("warnings", []))
    return {
        "generated_at": generated_at(seed),
        "validator_version": "semantic_alpha_validator_v1",
        "input_file_status": input_status,
        "total_candidates_read": len(rows),
        "status_distribution": {key: status_distribution[key] for key in sorted(status_distribution)},
        "reason_distribution": {key: reason_distribution[key] for key in sorted(reason_distribution)},
        "warning_distribution": {key: warning_distribution[key] for key in sorted(warning_distribution)},
        "manual_review_required": True,
        "auto_submit_allowed": False,
        "auto_simulate_allowed": False,
        "sidecar_only": True,
        "risk_warnings": [
            "Semantic validation is a sidecar pre-check, not a WorldQuant compiler.",
            "Review rows manually before any simulation planning.",
            "No API, submission, simulation, database, or runtime generation action was performed.",
        ],
    }


def render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Semantic Alpha Validation Summary",
        "",
        "## Summary",
        "",
        f"- generated_at: {summary.get('generated_at')}",
        f"- validator_version: {summary.get('validator_version')}",
        f"- total_candidates_read: {summary.get('total_candidates_read', 0)}",
        f"- sidecar_only: {summary.get('sidecar_only')}",
        f"- auto_submit_allowed: {summary.get('auto_submit_allowed')}",
        f"- auto_simulate_allowed: {summary.get('auto_simulate_allowed')}",
        "",
        "## Status Distribution",
        "",
    ]
    _append_distribution(lines, summary.get("status_distribution"))
    lines.extend(["", "## Reason Distribution", ""])
    _append_distribution(lines, summary.get("reason_distribution"))
    lines.extend(["", "## Warning Distribution", ""])
    _append_distribution(lines, summary.get("warning_distribution"))
    lines.extend(["", "## Warnings", ""])
    for warning in summary.get("risk_warnings", []):
        lines.append(f"- {warning}")
    return "\n".join(lines) + "\n"


def write_jsonl(path: str | Path, records: Sequence[dict[str, Any]]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )
    os.replace(tmp_path, out_path)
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


def generated_at(seed: int | None) -> str:
    if seed is not None:
        return "1970-01-01T00:00:00+00:00"
    return datetime.now(timezone.utc).isoformat()


def _append_distribution(lines: list[str], distribution: Any) -> None:
    if isinstance(distribution, dict) and distribution:
        for key in sorted(distribution):
            lines.append(f"- {key}: {distribution[key]}")
    else:
        lines.append("- None.")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate alpha candidate semantics into sidecar files.")
    parser.add_argument("--candidates", default=str(DEFAULTS["candidates"]))
    parser.add_argument("--out", default=str(DEFAULTS["out"]))
    parser.add_argument("--summary-out", default=str(DEFAULTS["summary_out"]))
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)

    rows, summary = validate_semantic_alpha_candidates(candidates_path=args.candidates, seed=args.seed)
    write_jsonl(args.out, rows)
    write_text(args.summary_out, render_markdown(summary))
    print(f"Semantic alpha validation results written: {args.out}")
    print(f"Semantic alpha validation summary written: {args.summary_out}")
    print(f"Total candidates read: {summary['total_candidates_read']}")
    print(f"Status distribution: {summary['status_distribution']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
