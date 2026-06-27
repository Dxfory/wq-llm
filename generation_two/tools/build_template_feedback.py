"""Build offline template feedback scorecards from P1C quality-gate results.

This P2 sidecar tool reads local JSONL artifacts and writes sidecar memory and
report files only. It does not call APIs, read credentials, write databases, or
automate Submit Alpha.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
import uuid
from pathlib import Path
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "generation_two" / "core"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from template_feedback_engine import build_template_feedback


DEFAULT_QUALITY_GATE_RESULTS = ROOT / "generation_two" / "memory" / "headless_quality_gate_results.jsonl"
DEFAULT_NORMALIZED_RESULTS = ROOT / "generation_two" / "memory" / "headless_simulation_results_normalized.jsonl"
DEFAULT_QUEUE = ROOT / "generation_two" / "memory" / "batch_simulation_queue.jsonl"
DEFAULT_CHUNKS_GLOB = str(ROOT / "generation_two" / "memory" / "batch_simulation_chunks" / "batch_simulation_queue_chunk_*.jsonl")
DEFAULT_OUT_FEEDBACK = ROOT / "generation_two" / "memory" / "template_feedback_results.jsonl"
DEFAULT_OUT_SCORECARD = ROOT / "generation_two" / "memory" / "template_scorecard.jsonl"
DEFAULT_OUT_ACTIVE = ROOT / "generation_two" / "memory" / "template_active_pool.jsonl"
DEFAULT_OUT_COOLDOWN = ROOT / "generation_two" / "memory" / "template_cooldown_pool.jsonl"
DEFAULT_OUT_RETIRED = ROOT / "generation_two" / "memory" / "template_retired_pool.jsonl"
DEFAULT_SUMMARY_OUT = ROOT / "generation_two" / "reports" / "template_feedback_summary.md"


def build_template_feedback_outputs(
    *,
    quality_gate_results: str | Path = DEFAULT_QUALITY_GATE_RESULTS,
    normalized_results: str | Path = DEFAULT_NORMALIZED_RESULTS,
    queue: str | Path = DEFAULT_QUEUE,
    chunks_glob: str = DEFAULT_CHUNKS_GLOB,
    out_feedback: str | Path = DEFAULT_OUT_FEEDBACK,
    out_scorecard: str | Path = DEFAULT_OUT_SCORECARD,
    out_active: str | Path = DEFAULT_OUT_ACTIVE,
    out_cooldown: str | Path = DEFAULT_OUT_COOLDOWN,
    out_retired: str | Path = DEFAULT_OUT_RETIRED,
    summary_out: str | Path = DEFAULT_SUMMARY_OUT,
    dry_run: bool = False,
    max_records: int | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    quality_rows, quality_malformed = _read_jsonl(Path(quality_gate_results), limit=max_records)
    normalized_rows, normalized_malformed = _read_jsonl(Path(normalized_results))
    queue_rows, queue_malformed = _read_jsonl(Path(queue))
    chunk_rows, chunk_malformed = _read_chunk_rows(chunks_glob)
    merged_rows = _merge_normalized_rows(quality_rows, normalized_rows)
    result = build_template_feedback(merged_rows, queue_rows=[*queue_rows, *chunk_rows])
    summary = dict(result["summary"])
    summary.update(
        {
            "dry_run": dry_run,
            "quality_gate_results": str(Path(quality_gate_results)),
            "normalized_results": str(Path(normalized_results)),
            "queue": str(Path(queue)),
            "chunks_glob": chunks_glob,
            "quality_malformed_lines": quality_malformed,
            "normalized_malformed_lines": normalized_malformed,
            "queue_malformed_lines": queue_malformed,
            "chunk_malformed_lines": chunk_malformed,
        }
    )
    result["summary"] = summary

    if not dry_run:
        _write_jsonl_atomic(Path(out_feedback), result["feedback_records"])
        _write_jsonl_atomic(Path(out_scorecard), result["scorecards"])
        _write_jsonl_atomic(Path(out_active), result["active_pool"])
        _write_jsonl_atomic(Path(out_cooldown), result["cooldown_pool"])
        _write_jsonl_atomic(Path(out_retired), result["retired_pool"])
        _write_text_atomic(Path(summary_out), render_markdown_summary(result))

    if verbose:
        print(f"Feedback records: {len(result['feedback_records'])}")
        print(f"Scorecards: {len(result['scorecards'])}")
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build offline template feedback scorecards from P1C quality-gate results.")
    parser.add_argument("--quality-gate-results", default=str(DEFAULT_QUALITY_GATE_RESULTS))
    parser.add_argument("--normalized-results", default=str(DEFAULT_NORMALIZED_RESULTS))
    parser.add_argument("--queue", default=str(DEFAULT_QUEUE))
    parser.add_argument("--chunks-glob", default=DEFAULT_CHUNKS_GLOB)
    parser.add_argument("--out-feedback", default=str(DEFAULT_OUT_FEEDBACK))
    parser.add_argument("--out-scorecard", default=str(DEFAULT_OUT_SCORECARD))
    parser.add_argument("--out-active", default=str(DEFAULT_OUT_ACTIVE))
    parser.add_argument("--out-cooldown", default=str(DEFAULT_OUT_COOLDOWN))
    parser.add_argument("--out-retired", default=str(DEFAULT_OUT_RETIRED))
    parser.add_argument("--summary-out", default=str(DEFAULT_SUMMARY_OUT))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-records", type=int, default=None)
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    result = build_template_feedback_outputs(
        quality_gate_results=args.quality_gate_results,
        normalized_results=args.normalized_results,
        queue=args.queue,
        chunks_glob=args.chunks_glob,
        out_feedback=args.out_feedback,
        out_scorecard=args.out_scorecard,
        out_active=args.out_active,
        out_cooldown=args.out_cooldown,
        out_retired=args.out_retired,
        summary_out=args.summary_out,
        dry_run=args.dry_run,
        max_records=args.max_records,
        verbose=args.verbose,
    )
    summary = result["summary"]
    print(f"Template feedback mode: {'dry-run' if args.dry_run else 'write'}")
    print(f"Rows read: {summary['total_rows_read']}")
    print(f"Templates found: {summary['total_templates_found']}")
    print(f"Rows excluded from punishment: {summary['rows_excluded_from_punishment']}")
    print(f"Status distribution: {summary['status_distribution']}")
    print(f"Feedback signal distribution: {summary['feedback_signal_distribution']}")
    print("Submit Alpha: not performed")
    return 0


def render_markdown_summary(result: Mapping[str, Any]) -> str:
    summary = result["summary"]
    scorecards = list(result["scorecards"])
    lines = [
        "# Template Feedback Summary",
        "",
        "Submit Alpha remains manual. No Submit Alpha action was performed.",
        "",
        "## Run Summary",
        "",
        f"- total rows read: {summary['total_rows_read']}",
        f"- total templates found: {summary['total_templates_found']}",
        f"- rows excluded from punishment: {summary['rows_excluded_from_punishment']}",
        f"- dry_run: {summary['dry_run']}",
        f"- quality malformed lines: {summary['quality_malformed_lines']}",
        f"- normalized malformed lines: {summary['normalized_malformed_lines']}",
        f"- queue malformed lines: {summary['queue_malformed_lines']}",
        f"- chunk malformed lines: {summary['chunk_malformed_lines']}",
        "",
        "## Status Distribution",
        "",
    ]
    _append_counter(lines, summary["status_distribution"])
    lines.extend(["", "## Feedback Signal Distribution", ""])
    _append_counter(lines, summary["feedback_signal_distribution"])
    lines.extend(["", "## Top Active Templates", ""])
    _append_scorecards(lines, [row for row in scorecards if row["template_status"] == "active"])
    lines.extend(["", "## Top Experimental Templates", ""])
    _append_scorecards(lines, [row for row in scorecards if row["template_status"] == "experimental"])
    lines.extend(["", "## Top Cooldown Templates", ""])
    _append_scorecards(lines, [row for row in scorecards if row["template_status"] == "cooldown"])
    lines.extend(["", "## Retired Templates", ""])
    _append_scorecards(lines, [row for row in scorecards if row["template_status"] == "retired"])
    lines.extend(["", "## Insufficient Evidence Templates", ""])
    _append_scorecards(lines, [row for row in scorecards if row["template_status"] == "insufficient_evidence"], limit=20)
    lines.extend(
        [
            "",
            "## Safety Notes",
            "",
            "- retry_or_ignore rows did not reduce template_score.",
            "- insufficient_data/not_simulated rows did not reduce template_score.",
            "- lifecycle, platform, API, timeout, and rate-limit rows were excluded from punishment.",
            "- This is a sidecar report only; GUI, Step4, Step5, Step6, DB, simulator, and submission behavior were not changed.",
            "",
            "## Next Recommended P3 Step",
            "",
            "Use this scorecard as read-only evidence for a feature-flagged Step4 Template Lab design. Do not connect it to generation until flags-off legacy behavior is covered by tests.",
        ]
    )
    return "\n".join(lines) + "\n"


def _merge_normalized_rows(quality_rows: list[dict[str, Any]], normalized_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not normalized_rows:
        return quality_rows
    index: dict[str, dict[str, Any]] = {}
    for row in normalized_rows:
        for key in ("result_id", "candidate_hash", "expression_hash"):
            value = _text(row.get(key))
            if value and value not in index:
                index[value] = row
    merged: list[dict[str, Any]] = []
    for row in quality_rows:
        clone = dict(row)
        original = clone.get("original_record")
        if not isinstance(original, dict):
            original = {}
        joined = None
        for key in ("result_id", "candidate_hash", "expression_hash"):
            value = _text(row.get(key))
            if value and value in index:
                joined = index[value]
                break
        if joined:
            enriched = dict(joined)
            enriched.update(original)
            clone["original_record"] = enriched
        merged.append(clone)
    return merged


def _read_jsonl(path: Path, *, limit: int | None = None) -> tuple[list[dict[str, Any]], int]:
    if not path.exists():
        return [], 0
    rows: list[dict[str, Any]] = []
    malformed = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if limit is not None and len(rows) >= limit:
                break
            stripped = line.strip()
            if not stripped:
                continue
            try:
                value = json.loads(stripped)
            except json.JSONDecodeError:
                malformed += 1
                continue
            if isinstance(value, dict):
                rows.append(value)
            else:
                malformed += 1
    return rows, malformed


def _read_chunk_rows(pattern: str) -> tuple[list[dict[str, Any]], int]:
    rows: list[dict[str, Any]] = []
    malformed = 0
    for filename in sorted(glob.glob(pattern)):
        chunk_rows, chunk_malformed = _read_jsonl(Path(filename))
        rows.extend(chunk_rows)
        malformed += chunk_malformed
    return rows, malformed


def _write_jsonl_atomic(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _temp_path(path)
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False))
            handle.write("\n")
    _backup_existing(path)
    os.replace(tmp, path)


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _temp_path(path)
    tmp.write_text(text, encoding="utf-8")
    _backup_existing(path)
    os.replace(tmp, path)


def _backup_existing(path: Path) -> None:
    if path.exists():
        backup = path.with_name(f"{path.name}.{_backup_tag()}.bak")
        shutil.copy2(path, backup)


def _temp_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")


def _backup_tag() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")


def _append_counter(lines: list[str], values: Mapping[str, int]) -> None:
    if not values:
        lines.append("- None")
        return
    for key, value in values.items():
        lines.append(f"- {key}: {value}")


def _append_scorecards(lines: list[str], rows: list[Mapping[str, Any]], *, limit: int = 10) -> None:
    if not rows:
        lines.append("- None")
        return
    ordered = sorted(rows, key=lambda row: row.get("template_score") or 0, reverse=True)
    for row in ordered[:limit]:
        lines.append(
            f"- template_id={row.get('template_id')} status={row.get('template_status')} "
            f"score={row.get('template_score')} confidence={row.get('confidence_score')} "
            f"records={row.get('total_records')} simulated={row.get('simulated_records')}"
        )


def _text(value: Any) -> str:
    if value is None or isinstance(value, bool):
        return ""
    return str(value).strip()


if __name__ == "__main__":
    sys.exit(main())
