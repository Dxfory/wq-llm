"""Run the offline P1C quality gate over normalized headless results."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Sequence


ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "generation_two" / "core"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from quality_gate import QualityGateConfig, evaluate_quality_gate, load_quality_gate_config


DEFAULT_INPUT_PATH = ROOT / "generation_two" / "memory" / "headless_simulation_results_normalized.jsonl"
DEFAULT_OUTPUT_PATH = ROOT / "generation_two" / "memory" / "headless_quality_gate_results.jsonl"
DEFAULT_REVIEW_POOL_PATH = ROOT / "generation_two" / "memory" / "headless_submit_review_pool.jsonl"
DEFAULT_REJECTED_PATH = ROOT / "generation_two" / "memory" / "headless_quality_rejected_memory.jsonl"
DEFAULT_REPORT_PATH = ROOT / "generation_two" / "reports" / "quality_gate_summary.md"


def run_quality_gate(
    *,
    input_path: str | Path = DEFAULT_INPUT_PATH,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    review_pool_path: str | Path = DEFAULT_REVIEW_POOL_PATH,
    rejected_path: str | Path = DEFAULT_REJECTED_PATH,
    report_path: str | Path = DEFAULT_REPORT_PATH,
    config_path: str | Path | None = None,
    dry_run: bool = False,
    limit: int | None = None,
    min_sharpe: float | None = None,
    min_fitness: float | None = None,
    min_turnover: float | None = None,
    max_turnover: float | None = None,
    quality_score_min: float | None = None,
) -> dict[str, Any]:
    config = load_quality_gate_config(config_path).with_overrides(
        min_sharpe=min_sharpe,
        min_fitness=min_fitness,
        min_turnover=min_turnover,
        max_turnover=max_turnover,
        quality_score_min_for_review=quality_score_min,
    )
    source = Path(input_path)
    records, malformed = _read_jsonl(source, limit=limit)
    decisions = [evaluate_quality_gate(record, config) for record in records]
    review = [row for row in decisions if row["gate_decision"] == "submit_review"]
    rejected = [row for row in decisions if row["gate_decision"] == "quality_reject"]
    summary = _summary(records, decisions, malformed, source, config, dry_run)

    if not dry_run:
        _write_jsonl_atomic(Path(output_path), decisions)
        _write_jsonl_atomic(Path(review_pool_path), review)
        _write_jsonl_atomic(Path(rejected_path), rejected)
        _write_text_atomic(Path(report_path), render_markdown_report(summary, decisions))

    return {
        "summary": summary,
        "decisions": decisions,
        "review_records": review,
        "rejected_records": rejected,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run offline quality gate over normalized headless results.")
    parser.add_argument("--input-path", default=str(DEFAULT_INPUT_PATH))
    parser.add_argument("--output-path", default=str(DEFAULT_OUTPUT_PATH))
    parser.add_argument("--review-pool-path", default=str(DEFAULT_REVIEW_POOL_PATH))
    parser.add_argument("--rejected-path", default=str(DEFAULT_REJECTED_PATH))
    parser.add_argument("--report-path", default=str(DEFAULT_REPORT_PATH))
    parser.add_argument("--config-path", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--min-sharpe", type=float, default=None)
    parser.add_argument("--min-fitness", type=float, default=None)
    parser.add_argument("--min-turnover", type=float, default=None)
    parser.add_argument("--max-turnover", type=float, default=None)
    parser.add_argument("--quality-score-min", type=float, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    result = run_quality_gate(
        input_path=args.input_path,
        output_path=args.output_path,
        review_pool_path=args.review_pool_path,
        rejected_path=args.rejected_path,
        report_path=args.report_path,
        config_path=args.config_path,
        dry_run=args.dry_run,
        limit=args.limit,
        min_sharpe=args.min_sharpe,
        min_fitness=args.min_fitness,
        min_turnover=args.min_turnover,
        max_turnover=args.max_turnover,
        quality_score_min=args.quality_score_min,
    )
    summary = result["summary"]
    print(f"Quality gate mode: {'dry-run' if args.dry_run else 'write'}")
    print(f"Input records: {summary['total_input_records']}")
    print(f"submit_review: {summary['submit_review_count']}")
    print(f"quality_reject: {summary['quality_reject_count']}")
    print(f"retry_or_ignore: {summary['retry_or_ignore_count']}")
    print(f"insufficient_data: {summary['insufficient_data_count']}")
    print(f"unknown_review: {summary['unknown_review_count']}")
    print("Submit Alpha: not performed")
    return 0


def render_markdown_report(summary: dict[str, Any], decisions: list[dict[str, Any]]) -> str:
    lines = [
        "# Quality Gate Summary",
        "",
        "No Submit Alpha action was performed.",
        "",
        "## Counts",
        "",
        f"- total_input_records: {summary['total_input_records']}",
        f"- malformed_lines: {summary['malformed_lines']}",
        f"- submit_review_count: {summary['submit_review_count']}",
        f"- quality_reject_count: {summary['quality_reject_count']}",
        f"- retry_or_ignore_count: {summary['retry_or_ignore_count']}",
        f"- insufficient_data_count: {summary['insufficient_data_count']}",
        f"- unknown_review_count: {summary['unknown_review_count']}",
        f"- average_quality_score_accepted: {summary['average_quality_score_accepted']}",
        "",
        "## Threshold Config Used",
        "",
    ]
    for key, value in summary["config"].items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Top Accepted Candidates", ""])
    accepted = sorted(
        [row for row in decisions if row["gate_decision"] == "submit_review"],
        key=lambda row: row.get("quality_score") or 0,
        reverse=True,
    )
    if not accepted:
        lines.append("- None")
    for row in accepted[:10]:
        lines.append(
            f"- result_id={row.get('result_id')} alpha_id={row.get('alpha_id')} "
            f"quality_score={row.get('quality_score')} family_hash={row.get('family_hash')}"
        )
    lines.extend(["", "## Rejection Reason Distribution", ""])
    _append_counter(lines, summary["rejection_reason_distribution"])
    lines.extend(["", "## Retry/Lifecycle Failure Distribution", ""])
    _append_counter(lines, summary["retry_lifecycle_distribution"])
    lines.extend(["", "## Warning Distribution", ""])
    _append_counter(lines, summary["warning_distribution"])
    return "\n".join(lines) + "\n"


def _summary(
    records: list[dict[str, Any]],
    decisions: list[dict[str, Any]],
    malformed: int,
    input_path: Path,
    config: QualityGateConfig,
    dry_run: bool,
) -> dict[str, Any]:
    decision_counts = Counter(row["gate_decision"] for row in decisions)
    accepted_scores = [row["quality_score"] for row in decisions if row["gate_decision"] == "submit_review" and row["quality_score"] is not None]
    retry_distribution = Counter(row["gate_reason"] for row in decisions if row["gate_decision"] == "retry_or_ignore")
    rejection_distribution = Counter(row["gate_reason"] for row in decisions if row["gate_decision"] == "quality_reject")
    warning_distribution: Counter[str] = Counter()
    for row in decisions:
        for warning in row.get("warnings") or []:
            warning_distribution[str(warning)] += 1
    return {
        "input_path": str(input_path),
        "dry_run": dry_run,
        "total_input_records": len(records),
        "malformed_lines": malformed,
        "submit_review_count": decision_counts.get("submit_review", 0),
        "quality_reject_count": decision_counts.get("quality_reject", 0),
        "retry_or_ignore_count": decision_counts.get("retry_or_ignore", 0),
        "insufficient_data_count": decision_counts.get("insufficient_data", 0),
        "unknown_review_count": decision_counts.get("unknown_review", 0),
        "average_quality_score_accepted": round(sum(accepted_scores) / len(accepted_scores), 6) if accepted_scores else None,
        "rejection_reason_distribution": dict(sorted(rejection_distribution.items())),
        "retry_lifecycle_distribution": dict(sorted(retry_distribution.items())),
        "warning_distribution": dict(sorted(warning_distribution.items())),
        "config": {
            "min_sharpe": config.min_sharpe,
            "min_fitness": config.min_fitness,
            "min_turnover": config.min_turnover,
            "max_turnover": config.max_turnover,
            "max_drawdown": config.max_drawdown,
            "min_margin": config.min_margin,
            "warning_penalty": config.warning_penalty,
            "pending_correlation_penalty": config.pending_correlation_penalty,
            "quality_score_min_for_review": config.quality_score_min_for_review,
        },
    }


def _read_jsonl(path: Path, *, limit: int | None = None) -> tuple[list[dict[str, Any]], int]:
    if not path.exists():
        return [], 0
    records: list[dict[str, Any]] = []
    malformed = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if limit is not None and len(records) >= limit:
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
                records.append(value)
            else:
                malformed += 1
    return records, malformed


def _write_jsonl_atomic(path: Path, records: Sequence[dict[str, Any]]) -> None:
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


def _append_counter(lines: list[str], values: dict[str, int]) -> None:
    if not values:
        lines.append("- None")
        return
    for key, value in values.items():
        lines.append(f"- {key}: {value}")


if __name__ == "__main__":
    sys.exit(main())
