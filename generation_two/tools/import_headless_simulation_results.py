"""Import local headless simulation result JSONL files into normalized memory.

P1A standalone tool. It is offline-only: no WorldQuant API calls, no DB writes,
no GUI imports, no credential access, and no Submit Alpha automation.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import uuid
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence


ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "generation_two" / "core"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from result_normalizer import NormalizerDefaults, normalize_result_row

DEFAULT_INPUT_DIR = ROOT / "generation_two" / "memory" / "batch_simulation_results"
DEFAULT_OUTPUT_DIR = ROOT / "generation_two" / "memory"
DEFAULT_REPORT_PATH = ROOT / "generation_two" / "reports" / "headless_simulation_import_summary.md"

NORMALIZED_NAME = "headless_simulation_results_normalized.jsonl"
SUCCESS_NAME = "headless_successful_alpha_memory.jsonl"
REJECTED_NAME = "headless_rejected_alpha_memory.jsonl"
TIMEOUT_NAME = "headless_timeout_alpha_memory.jsonl"

SUCCESS_STATUSES = {"success", "warning_only", "pending_correlation"}
TIMEOUT_STATUSES = {"timeout"}
REJECTED_STATUSES = {
    "fastexpr_error",
    "syntax_error",
    "is_period_mismatch",
    "metric_fail",
    "critical_check_fail",
    "api_error",
    "unknown",
}


@dataclass
class ImportResult:
    normalized_records: list[dict[str, Any]]
    successful_records: list[dict[str, Any]]
    rejected_records: list[dict[str, Any]]
    timeout_records: list[dict[str, Any]]
    summary: dict[str, Any]


def import_headless_simulation_results(
    *,
    input_dir: str | Path = DEFAULT_INPUT_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    report_path: str | Path = DEFAULT_REPORT_PATH,
    include_dry_run: bool = False,
    dry_run: bool = False,
    limit: int | None = None,
    imported_at: str | None = None,
) -> ImportResult:
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    report = Path(report_path)
    imported_at = imported_at or _utc_now()
    files = sorted(input_path.glob("batch_simulation_results_chunk_*.jsonl")) if input_path.exists() else []

    normalized: list[dict[str, Any]] = []
    successful: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    timeouts: list[dict[str, Any]] = []
    status_counts: Counter[str] = Counter()
    input_status: list[dict[str, Any]] = []
    seen_candidate_hashes: set[str] = set()
    seen_alpha_ids: set[str] = set()

    counters = Counter()
    stop = False
    for file_path in files:
        file_rows = 0
        malformed = 0
        for line_number, raw in _iter_jsonl(file_path):
            if limit is not None and counters["raw_records_read"] >= limit:
                stop = True
                break
            if raw is None:
                malformed += 1
                counters["malformed_lines"] += 1
                continue
            counters["raw_records_read"] += 1
            file_rows += 1
            record = normalize_result_row(
                raw,
                source_file=str(file_path),
                defaults=NormalizerDefaults(imported_at=imported_at),
            )
            status = record["normalized_status"]
            status_counts[status] += 1

            if status == "dry_run" and not include_dry_run:
                counters["dry_run_skipped"] += 1
                continue

            candidate_key = str(record.get("candidate_hash") or "")
            alpha_id = str(record.get("alpha_id") or "")
            if candidate_key and candidate_key in seen_candidate_hashes:
                counters["duplicate_candidate_hash_skipped"] += 1
                continue
            if alpha_id and alpha_id in seen_alpha_ids:
                counters["duplicate_alpha_id_skipped"] += 1
                continue

            if candidate_key:
                seen_candidate_hashes.add(candidate_key)
            if alpha_id:
                seen_alpha_ids.add(alpha_id)

            normalized.append(record)
            if status in SUCCESS_STATUSES:
                successful.append(record)
            elif status in TIMEOUT_STATUSES:
                timeouts.append(record)
            elif status in REJECTED_STATUSES:
                rejected.append(record)
        input_status.append({"path": str(file_path), "records_read": file_rows, "malformed_lines": malformed})
        if stop:
            break

    summary = {
        "imported_at": imported_at,
        "input_dir": str(input_path),
        "output_dir": str(output_path),
        "report_path": str(report),
        "input_file_count": len(files),
        "input_files": input_status,
        "include_dry_run": include_dry_run,
        "dry_run": dry_run,
        "limit": limit,
        "raw_records_read": counters["raw_records_read"],
        "malformed_lines": counters["malformed_lines"],
        "dry_run_skipped": counters["dry_run_skipped"],
        "duplicate_candidate_hash_skipped": counters["duplicate_candidate_hash_skipped"],
        "duplicate_alpha_id_skipped": counters["duplicate_alpha_id_skipped"],
        "normalized_count": len(normalized),
        "successful_count": len(successful),
        "rejected_count": len(rejected),
        "timeout_count": len(timeouts),
        "status_distribution": dict(sorted(status_counts.items())),
        "outputs": _output_paths(output_path, report),
        "warning": "Offline sidecar import only; no WorldQuant API, DB write, GUI import, credential access, simulation, or Submit Alpha action.",
    }

    if not dry_run:
        _write_outputs(output_path, report, normalized, successful, rejected, timeouts, summary, imported_at)

    return ImportResult(
        normalized_records=normalized,
        successful_records=successful,
        rejected_records=rejected,
        timeout_records=timeouts,
        summary=summary,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Normalize local headless simulation result JSONL files.")
    parser.add_argument("--input-dir", default=str(DEFAULT_INPUT_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--report-path", default=str(DEFAULT_REPORT_PATH))
    parser.add_argument("--include-dry-run", action="store_true", help="Include dry-run rows in normalized output.")
    parser.add_argument("--dry-run", action="store_true", help="Preview import without writing final memory/report files.")
    parser.add_argument("--limit", type=int, default=None, help="Maximum raw records to read.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    result = import_headless_simulation_results(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        report_path=args.report_path,
        include_dry_run=args.include_dry_run,
        dry_run=args.dry_run,
        limit=args.limit,
    )
    summary = result.summary
    print(f"Headless result import mode: {'dry-run' if args.dry_run else 'write'}")
    print(f"Input files: {summary['input_file_count']}")
    print(f"Raw records read: {summary['raw_records_read']}")
    print(f"Normalized records: {summary['normalized_count']}")
    print(f"Successful records: {summary['successful_count']}")
    print(f"Rejected records: {summary['rejected_count']}")
    print(f"Timeout records: {summary['timeout_count']}")
    print(f"Dry-run rows skipped: {summary['dry_run_skipped']}")
    print(f"Duplicate rows skipped: {summary['duplicate_candidate_hash_skipped'] + summary['duplicate_alpha_id_skipped']}")
    return 0


def _iter_jsonl(path: Path) -> Iterable[tuple[int, dict[str, Any] | None]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                value = json.loads(stripped)
            except json.JSONDecodeError:
                yield line_number, None
                continue
            if not isinstance(value, dict):
                yield line_number, None
                continue
            yield line_number, value


def _write_outputs(
    output_dir: Path,
    report_path: Path,
    normalized: list[dict[str, Any]],
    successful: list[dict[str, Any]],
    rejected: list[dict[str, Any]],
    timeouts: list[dict[str, Any]],
    summary: dict[str, Any],
    imported_at: str,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    tag = _backup_tag(imported_at)
    _write_jsonl_atomic(output_dir / NORMALIZED_NAME, normalized, backup_tag=tag)
    _write_jsonl_atomic(output_dir / SUCCESS_NAME, successful, backup_tag=tag)
    _write_jsonl_atomic(output_dir / REJECTED_NAME, rejected, backup_tag=tag)
    _write_jsonl_atomic(output_dir / TIMEOUT_NAME, timeouts, backup_tag=tag)
    _write_text_atomic(report_path, render_markdown_report(summary), backup_tag=tag)


def render_markdown_report(summary: dict[str, Any]) -> str:
    lines = [
        "# Headless Simulation Import Summary",
        "",
        f"- imported_at: {summary['imported_at']}",
        f"- input_dir: {summary['input_dir']}",
        f"- output_dir: {summary['output_dir']}",
        f"- dry_run: {summary['dry_run']}",
        f"- include_dry_run: {summary['include_dry_run']}",
        f"- input_file_count: {summary['input_file_count']}",
        f"- raw_records_read: {summary['raw_records_read']}",
        f"- normalized_count: {summary['normalized_count']}",
        f"- successful_count: {summary['successful_count']}",
        f"- rejected_count: {summary['rejected_count']}",
        f"- timeout_count: {summary['timeout_count']}",
        f"- malformed_lines: {summary['malformed_lines']}",
        f"- dry_run_skipped: {summary['dry_run_skipped']}",
        f"- duplicate_candidate_hash_skipped: {summary['duplicate_candidate_hash_skipped']}",
        f"- duplicate_alpha_id_skipped: {summary['duplicate_alpha_id_skipped']}",
        "",
        "## Status Distribution",
        "",
    ]
    for status, count in summary["status_distribution"].items():
        lines.append(f"- {status}: {count}")
    lines.extend(["", "## Output Paths", ""])
    for name, path in summary["outputs"].items():
        lines.append(f"- {name}: {path}")
    lines.extend(["", "## Input Files", ""])
    for item in summary["input_files"]:
        lines.append(f"- {item['path']}: records_read={item['records_read']}, malformed_lines={item['malformed_lines']}")
    lines.extend(["", f"Warning: {summary['warning']}", ""])
    return "\n".join(lines)


def _output_paths(output_dir: Path, report_path: Path) -> dict[str, str]:
    return {
        "normalized": str(output_dir / NORMALIZED_NAME),
        "successful": str(output_dir / SUCCESS_NAME),
        "rejected": str(output_dir / REJECTED_NAME),
        "timeout": str(output_dir / TIMEOUT_NAME),
        "report": str(report_path),
    }


def _write_jsonl_atomic(path: Path, records: Sequence[dict[str, Any]], *, backup_tag: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _temp_path(path)
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False))
            handle.write("\n")
    _backup_existing(path, backup_tag)
    os.replace(tmp, path)


def _write_text_atomic(path: Path, text: str, *, backup_tag: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _temp_path(path)
    tmp.write_text(text, encoding="utf-8")
    _backup_existing(path, backup_tag)
    os.replace(tmp, path)


def _backup_existing(path: Path, backup_tag: str) -> None:
    if path.exists():
        backup = path.with_name(f"{path.name}.{backup_tag}.bak")
        shutil.copy2(path, backup)


def _temp_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")


def _backup_tag(imported_at: str) -> str:
    return "".join(ch for ch in imported_at if ch.isdigit())[:14] or "backup"


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


if __name__ == "__main__":
    sys.exit(main())
