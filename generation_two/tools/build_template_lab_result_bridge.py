"""Build local Template Lab result bridge outputs.

This P5B sidecar reads local Template Lab simulation result JSONL files,
enriches them with queue metadata, and can run local-only quality gate and
template feedback adapters. It does not call APIs, access credentials, write
databases, or automate Submit Alpha.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "generation_two" / "core"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from quality_gate import evaluate_quality_gate
from template_feedback_engine import build_template_feedback
from template_lab_result_bridge import (
    BRIDGE_SKIPPED_LIMIT,
    build_template_lab_feedback_bridge,
    load_glob,
    load_glob_with_status,
    load_template_lab_queue_index,
    render_bridge_summary,
    write_bridge_outputs,
)


DEFAULT_RESULTS_GLOB = str(ROOT / "generation_two" / "memory" / "template_lab_simulation_results" / "template_lab_results_chunk_*.jsonl")
DEFAULT_HISTORICAL_RESULTS_GLOB = str(ROOT / "generation_two" / "memory" / "template_lab_simulation_results" / "template_lab_*.jsonl")
DEFAULT_QUEUE = ROOT / "generation_two" / "memory" / "template_lab_simulation_queue.jsonl"
DEFAULT_CHUNKS_GLOB = str(ROOT / "generation_two" / "memory" / "template_lab_simulation_chunks" / "template_lab_queue_chunk_*.jsonl")
DEFAULT_OUT_NORMALIZED = ROOT / "generation_two" / "memory" / "template_lab_normalized_results.jsonl"
DEFAULT_OUT_QUALITY_INPUT = ROOT / "generation_two" / "memory" / "template_lab_quality_gate_input.jsonl"
DEFAULT_OUT_QUALITY_RESULTS = ROOT / "generation_two" / "memory" / "template_lab_quality_gate_results.jsonl"
DEFAULT_OUT_SUBMIT_REVIEW = ROOT / "generation_two" / "memory" / "template_lab_submit_review_pool.jsonl"
DEFAULT_OUT_REJECTED = ROOT / "generation_two" / "memory" / "template_lab_quality_rejected_memory.jsonl"
DEFAULT_OUT_TIMEOUT = ROOT / "generation_two" / "memory" / "template_lab_timeout_memory.jsonl"
DEFAULT_SUMMARY = ROOT / "generation_two" / "reports" / "template_lab_result_bridge_summary.md"
DEFAULT_QUALITY_SUMMARY = ROOT / "generation_two" / "reports" / "template_lab_quality_gate_summary.md"
DEFAULT_OUT_TEMPLATE_FEEDBACK = ROOT / "generation_two" / "memory" / "template_lab_template_feedback_results.jsonl"
DEFAULT_OUT_TEMPLATE_SCORECARD = ROOT / "generation_two" / "memory" / "template_lab_template_scorecard.jsonl"
DEFAULT_OUT_TEMPLATE_ACTIVE = ROOT / "generation_two" / "memory" / "template_lab_template_active_pool.jsonl"
DEFAULT_OUT_TEMPLATE_COOLDOWN = ROOT / "generation_two" / "memory" / "template_lab_template_cooldown_pool.jsonl"
DEFAULT_OUT_TEMPLATE_RETIRED = ROOT / "generation_two" / "memory" / "template_lab_template_retired_pool.jsonl"
DEFAULT_TEMPLATE_FEEDBACK_SUMMARY = ROOT / "generation_two" / "reports" / "template_lab_template_feedback_summary.md"


METRIC_ONLY_REJECT_REASONS = {
    "low_sharpe",
    "low_fitness",
    "turnover_below_min",
    "turnover_above_max",
    "drawdown_above_max",
    "margin_below_min",
    "quality_score_below_min",
}


def build_template_lab_result_bridge_outputs(
    *,
    results_glob: str = DEFAULT_RESULTS_GLOB,
    historical_results_glob: str | None = DEFAULT_HISTORICAL_RESULTS_GLOB,
    queue: str | Path = DEFAULT_QUEUE,
    chunks_glob: str = DEFAULT_CHUNKS_GLOB,
    out_normalized: str | Path = DEFAULT_OUT_NORMALIZED,
    out_quality_input: str | Path = DEFAULT_OUT_QUALITY_INPUT,
    out_quality_results: str | Path = DEFAULT_OUT_QUALITY_RESULTS,
    out_submit_review: str | Path = DEFAULT_OUT_SUBMIT_REVIEW,
    out_rejected: str | Path = DEFAULT_OUT_REJECTED,
    out_timeout: str | Path = DEFAULT_OUT_TIMEOUT,
    summary_out: str | Path = DEFAULT_SUMMARY,
    quality_summary_out: str | Path = DEFAULT_QUALITY_SUMMARY,
    out_template_feedback: str | Path = DEFAULT_OUT_TEMPLATE_FEEDBACK,
    out_template_scorecard: str | Path = DEFAULT_OUT_TEMPLATE_SCORECARD,
    out_template_active: str | Path = DEFAULT_OUT_TEMPLATE_ACTIVE,
    out_template_cooldown: str | Path = DEFAULT_OUT_TEMPLATE_COOLDOWN,
    out_template_retired: str | Path = DEFAULT_OUT_TEMPLATE_RETIRED,
    template_feedback_summary_out: str | Path = DEFAULT_TEMPLATE_FEEDBACK_SUMMARY,
    run_quality_gate: bool = False,
    run_template_feedback: bool = False,
    dry_run: bool = False,
    max_records: int | None = None,
    verbose: bool = False,
    fail_on_empty: bool = False,
    no_overwrite_on_empty: bool = True,
    allow_empty_output: bool = False,
) -> dict[str, Any]:
    results, input_status = load_glob_with_status(results_glob, max_records=max_records)
    historical_results = _load_historical_results(historical_results_glob, primary_results_glob=results_glob, max_records=max_records)
    empty_input = input_status["matched_files"] == 0 or input_status["row_count"] == 0
    if empty_input and no_overwrite_on_empty and not allow_empty_output:
        summary_text = render_empty_input_summary(input_status)
        result = {
            "bridge": {
                "normalized": [],
                "quality_gate_input": [],
                "summary": {
                    "result_rows_read": 0,
                    "queue_metadata_rows_loaded": 0,
                    "rows_with_candidate_id": 0,
                    "rows_with_template_id": 0,
                    "rows_newly_enriched_candidate_id": 0,
                    "rows_newly_enriched_template_id": 0,
                    "rows_enriched_with_candidate_id": 0,
                    "rows_enriched_with_template_id": 0,
                    "rows_still_missing_template_id": 0,
                    "bridge_status_distribution": {},
                    "empty_input_detected": True,
                    "outputs_not_overwritten": True,
                    "input_status": input_status,
                },
            },
            "quality_gate": None,
            "template_feedback": None,
            "summary_text": summary_text,
            "empty_input_detected": True,
            "outputs_not_overwritten": True,
            "exit_code": 2 if fail_on_empty else 0,
        }
        if verbose:
            print("Warning: empty Template Lab bridge input detected; outputs were not overwritten.")
            print(f"Matched files: {input_status['matched_files']}")
            print(f"Result rows read: {input_status['row_count']}")
        return result

    queue_index = load_template_lab_queue_index(queue, chunks_glob)
    bridge = build_template_lab_feedback_bridge(results=results, queue_index=queue_index, historical_results=historical_results)
    bridge["summary"]["historical_result_rows_loaded"] = len(historical_results)
    normalized = bridge["normalized"]
    quality_input = [
        row for row in bridge["quality_gate_input"] if row.get("bridge_status") not in {BRIDGE_SKIPPED_LIMIT}
    ]
    skipped_limit_decisions = [
        _skipped_limit_quality_decision(row)
        for row in bridge["quality_gate_input"]
        if row.get("bridge_status") == BRIDGE_SKIPPED_LIMIT
    ]

    quality_gate_status = "not_run"
    quality_gate_result: dict[str, Any] | None = None
    quality_decisions: list[dict[str, Any]] | None = None
    if run_quality_gate or run_template_feedback:
        quality_gate_result = run_local_quality_gate(quality_input)
        if skipped_limit_decisions:
            quality_gate_result = _merge_quality_gate_decisions(quality_gate_result, skipped_limit_decisions)
        quality_decisions = quality_gate_result["decisions"]
        quality_gate_status = "run" if run_quality_gate else "in_memory_for_template_feedback"
        if run_quality_gate and not dry_run:
            _write_jsonl_atomic(Path(out_quality_results), quality_decisions)
            _write_jsonl_atomic(Path(out_submit_review), quality_gate_result["submit_review"])
            _write_jsonl_atomic(Path(out_rejected), quality_gate_result["rejected"])
            _write_text_atomic(Path(quality_summary_out), render_quality_gate_summary(quality_gate_result))

    template_feedback_status = "not_run"
    template_feedback_result: dict[str, Any] | None = None
    if run_template_feedback:
        template_feedback_result = build_template_feedback(quality_decisions or [], queue_rows=queue_index.values())
        template_feedback_status = "run"
        if not dry_run:
            _write_jsonl_atomic(Path(out_template_feedback), template_feedback_result["feedback_records"])
            _write_jsonl_atomic(Path(out_template_scorecard), template_feedback_result["scorecards"])
            _write_jsonl_atomic(Path(out_template_active), template_feedback_result["active_pool"])
            _write_jsonl_atomic(Path(out_template_cooldown), template_feedback_result["cooldown_pool"])
            _write_jsonl_atomic(Path(out_template_retired), template_feedback_result["retired_pool"])
            _write_text_atomic(Path(template_feedback_summary_out), render_template_feedback_summary(template_feedback_result))

    summary_text = render_bridge_summary(
        summary=bridge["summary"],
        normalized=normalized,
        out_normalized=out_normalized,
        out_quality_input=out_quality_input,
        summary_out=summary_out,
        quality_gate_status=quality_gate_status,
        template_feedback_status=template_feedback_status,
        dry_run=dry_run,
    )
    write_bridge_outputs(
        normalized=normalized,
        quality_gate_input=quality_input,
        summary_text=summary_text,
        out_normalized=out_normalized,
        out_quality_input=out_quality_input,
        out_timeout=out_timeout,
        summary_out=summary_out,
        dry_run=dry_run,
    )

    result = {
        "bridge": bridge,
        "quality_gate": quality_gate_result,
        "template_feedback": template_feedback_result,
        "summary_text": summary_text,
        "empty_input_detected": empty_input,
        "outputs_not_overwritten": False,
        "input_status": input_status,
        "exit_code": 0,
    }
    if verbose:
        summary = bridge["summary"]
        print(f"Result rows read: {summary['result_rows_read']}")
        print(f"Rows with candidate_id: {summary.get('rows_with_candidate_id', summary.get('rows_enriched_with_candidate_id', 0))}")
        print(f"Rows with template_id: {summary.get('rows_with_template_id', summary.get('rows_enriched_with_template_id', 0))}")
        print(f"Rows newly enriched with candidate_id: {summary.get('rows_newly_enriched_candidate_id', summary.get('rows_enriched_with_candidate_id', 0))}")
        print(f"Rows newly enriched with template_id: {summary.get('rows_newly_enriched_template_id', summary.get('rows_enriched_with_template_id', 0))}")
        print(f"Bridge status distribution: {summary['bridge_status_distribution']}")
        print(f"Quality gate status: {quality_gate_status}")
        print(f"Template feedback status: {template_feedback_status}")
    return result


def render_empty_input_summary(input_status: Mapping[str, Any]) -> str:
    return "\n".join(
        [
            "# Template Lab Result Bridge Summary",
            "",
            "Empty input detected.",
            "",
            "No outputs were overwritten. No WorldQuant API call was made. Submit Alpha remains manual.",
            "",
            "## Input",
            "",
            f"- results glob: {input_status.get('results_glob')}",
            f"- matched files: {input_status.get('matched_files', 0)}",
            f"- result rows read: {input_status.get('row_count', 0)}",
            "",
        ]
    )


def _load_historical_results(
    historical_results_glob: str | None,
    *,
    primary_results_glob: str,
    max_records: int | None,
) -> list[dict[str, Any]]:
    if not historical_results_glob:
        return []
    rows = load_glob(historical_results_glob, max_records=max_records)
    import glob

    primary_files = {_normalized_path_key(name) for name in glob.glob(primary_results_glob)}
    return [
        row
        for row in rows
        if _normalized_path_key(str(row.get("_source_file", ""))) not in primary_files
        and not _is_derived_bridge_artifact_path(str(row.get("_source_file", "")))
    ]


def _normalized_path_key(value: str) -> str:
    return str(Path(value)).replace("\\", "/").lower()


def _is_derived_bridge_artifact_path(value: str) -> bool:
    name = Path(value).name.lower()
    derived_markers = (
        "normalized_results",
        "quality_gate_input",
        "quality_gate_results",
        "quality_rejected_memory",
        "submit_review_pool",
        "timeout_memory",
        "template_feedback",
        "template_scorecard",
        "template_active_pool",
        "template_cooldown_pool",
        "template_retired_pool",
        "active_pool",
        "cooldown_pool",
        "retired_pool",
        "scorecard",
    )
    return any(marker in name for marker in derived_markers)


def run_local_quality_gate(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    decisions = [_adjust_template_lab_metric_failure(evaluate_quality_gate(row)) for row in rows]
    submit_review = [row for row in decisions if row.get("gate_decision") == "submit_review"]
    rejected = [row for row in decisions if row.get("gate_decision") == "quality_reject"]
    counts = Counter(row.get("gate_decision") for row in decisions)
    reasons = Counter(row.get("gate_reason") for row in decisions)
    summary = {
        "total_input_records": len(rows),
        "decision_distribution": dict(sorted(counts.items())),
        "reason_distribution": dict(sorted(reasons.items())),
        "submit_review_count": counts.get("submit_review", 0),
        "quality_reject_count": counts.get("quality_reject", 0),
        "retry_or_ignore_count": counts.get("retry_or_ignore", 0),
        "insufficient_data_count": counts.get("insufficient_data", 0),
        "unknown_review_count": counts.get("unknown_review", 0),
        "submit_alpha_performed": False,
    }
    return {"decisions": decisions, "submit_review": submit_review, "rejected": rejected, "summary": summary}


def _skipped_limit_quality_decision(row: Mapping[str, Any]) -> dict[str, Any]:
    reason = str(row.get("error_type") or row.get("error_message") or "skipped_limit")
    return {
        "schema_version": "2.0",
        "result_id": row.get("result_id"),
        "candidate_hash": row.get("candidate_hash"),
        "expression_hash": row.get("expression_hash"),
        "family_hash": row.get("family_hash"),
        "alpha_id": row.get("alpha_id"),
        "expression": row.get("expression"),
        "normalized_status": row.get("normalized_status"),
        "gate_decision": "insufficient_data",
        "gate_reason": reason if reason in {"max_submit_limit_reached", "max_poll_limit_reached", "skipped_limit", "not_submitted_due_to_limit", "not_selected_due_to_max_batch_size"} else "skipped_limit",
        "is_template_failure": False,
        "is_retryable_lifecycle_failure": False,
        "hard_gate_passed": False,
        "quality_score": None,
        "score_components": {},
        "failed_checks": [],
        "warnings": row.get("warnings") if isinstance(row.get("warnings"), list) else [],
        "submit_alpha_allowed": False,
        "auto_submit_allowed": False,
        "created_at": row.get("imported_at_utc") or row.get("created_at") or "",
        "original_record": dict(row),
    }


def _merge_quality_gate_decisions(base: Mapping[str, Any], extra_decisions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    decisions = [dict(row) for row in base.get("decisions", [])] + [dict(row) for row in extra_decisions]
    submit_review = [row for row in decisions if row.get("gate_decision") == "submit_review"]
    rejected = [row for row in decisions if row.get("gate_decision") == "quality_reject"]
    counts = Counter(row.get("gate_decision") for row in decisions)
    reasons = Counter(row.get("gate_reason") for row in decisions)
    summary = dict(base.get("summary") if isinstance(base.get("summary"), Mapping) else {})
    summary.update(
        {
            "total_input_records": len(decisions),
            "decision_distribution": dict(sorted(counts.items())),
            "reason_distribution": dict(sorted(reasons.items())),
            "submit_review_count": counts.get("submit_review", 0),
            "quality_reject_count": counts.get("quality_reject", 0),
            "retry_or_ignore_count": counts.get("retry_or_ignore", 0),
            "insufficient_data_count": counts.get("insufficient_data", 0),
            "unknown_review_count": counts.get("unknown_review", 0),
            "submit_alpha_performed": False,
        }
    )
    return {"decisions": decisions, "submit_review": submit_review, "rejected": rejected, "summary": summary}


def render_quality_gate_summary(result: Mapping[str, Any]) -> str:
    summary = result["summary"]
    lines = [
        "# Template Lab Quality Gate Summary",
        "",
        "No WorldQuant API call was made. Submit Alpha remains manual.",
        "",
        "## Counts",
        "",
        f"- total input records: {summary['total_input_records']}",
        f"- submit_review: {summary['submit_review_count']}",
        f"- quality_reject: {summary['quality_reject_count']}",
        f"- retry_or_ignore: {summary['retry_or_ignore_count']}",
        f"- insufficient_data: {summary['insufficient_data_count']}",
        f"- unknown_review: {summary['unknown_review_count']}",
        "",
        "## Decision Distribution",
        "",
    ]
    _append_counter(lines, summary["decision_distribution"])
    lines.extend(["", "## Reason Distribution", ""])
    _append_counter(lines, summary["reason_distribution"])
    lines.extend(
        [
            "",
            "Metric-only rejects from simulated Template Lab successes are kept as alpha-level evidence for template feedback unless structural compile/operator evidence exists.",
        ]
    )
    return "\n".join(lines) + "\n"


def render_template_feedback_summary(result: Mapping[str, Any]) -> str:
    summary = result["summary"]
    scorecards = list(result["scorecards"])
    lines = [
        "# Template Lab Template Feedback Summary",
        "",
        "No WorldQuant API call was made. Submit Alpha remains manual.",
        "",
        "## Counts",
        "",
        f"- total rows read: {summary['total_rows_read']}",
        f"- total templates found: {summary['total_templates_found']}",
        f"- rows excluded from punishment: {summary['rows_excluded_from_punishment']}",
        "",
        "## Status Distribution",
        "",
    ]
    _append_counter(lines, summary["status_distribution"])
    lines.extend(["", "## Feedback Signal Distribution", ""])
    _append_counter(lines, summary["feedback_signal_distribution"])
    lines.extend(["", "## Scorecards", ""])
    if not scorecards:
        lines.append("- None")
    for row in sorted(scorecards, key=lambda item: item.get("template_score") or 0, reverse=True)[:20]:
        lines.append(
            f"- template_id={row.get('template_id')} status={row.get('template_status')} "
            f"score={row.get('template_score')} confidence={row.get('confidence_score')} "
            f"signals={{positive:{row.get('positive_signal_count')}, alpha_negative:{row.get('alpha_negative_signal_count')}, "
            f"template_negative:{row.get('template_negative_signal_count')}, lifecycle:{row.get('lifecycle_neutral_count')}, "
            f"insufficient:{row.get('insufficient_data_neutral_count')}}}"
        )
    return "\n".join(lines) + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build local Template Lab result bridge outputs.")
    parser.add_argument("--results-glob", default=DEFAULT_RESULTS_GLOB)
    parser.add_argument("--historical-results-glob", default=DEFAULT_HISTORICAL_RESULTS_GLOB)
    parser.add_argument("--queue", default=str(DEFAULT_QUEUE))
    parser.add_argument("--chunks-glob", default=DEFAULT_CHUNKS_GLOB)
    parser.add_argument("--out-normalized", default=str(DEFAULT_OUT_NORMALIZED))
    parser.add_argument("--out-quality-input", default=str(DEFAULT_OUT_QUALITY_INPUT))
    parser.add_argument("--out-quality-results", default=str(DEFAULT_OUT_QUALITY_RESULTS))
    parser.add_argument("--out-submit-review", default=str(DEFAULT_OUT_SUBMIT_REVIEW))
    parser.add_argument("--out-rejected", default=str(DEFAULT_OUT_REJECTED))
    parser.add_argument("--out-timeout", default=str(DEFAULT_OUT_TIMEOUT))
    parser.add_argument("--summary-out", default=str(DEFAULT_SUMMARY))
    parser.add_argument("--quality-summary-out", default=str(DEFAULT_QUALITY_SUMMARY))
    parser.add_argument("--out-template-feedback", default=str(DEFAULT_OUT_TEMPLATE_FEEDBACK))
    parser.add_argument("--out-template-scorecard", default=str(DEFAULT_OUT_TEMPLATE_SCORECARD))
    parser.add_argument("--out-template-active", default=str(DEFAULT_OUT_TEMPLATE_ACTIVE))
    parser.add_argument("--out-template-cooldown", default=str(DEFAULT_OUT_TEMPLATE_COOLDOWN))
    parser.add_argument("--out-template-retired", default=str(DEFAULT_OUT_TEMPLATE_RETIRED))
    parser.add_argument("--template-feedback-summary-out", default=str(DEFAULT_TEMPLATE_FEEDBACK_SUMMARY))
    parser.add_argument("--run-quality-gate", action="store_true")
    parser.add_argument("--run-template-feedback", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-records", type=int, default=None)
    parser.add_argument("--fail-on-empty", action="store_true")
    parser.add_argument("--no-overwrite-on-empty", action="store_true", default=True)
    parser.add_argument("--allow-empty-output", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    result = build_template_lab_result_bridge_outputs(
        results_glob=args.results_glob,
        historical_results_glob=args.historical_results_glob,
        queue=args.queue,
        chunks_glob=args.chunks_glob,
        out_normalized=args.out_normalized,
        out_quality_input=args.out_quality_input,
        out_quality_results=args.out_quality_results,
        out_submit_review=args.out_submit_review,
        out_rejected=args.out_rejected,
        out_timeout=args.out_timeout,
        summary_out=args.summary_out,
        quality_summary_out=args.quality_summary_out,
        out_template_feedback=args.out_template_feedback,
        out_template_scorecard=args.out_template_scorecard,
        out_template_active=args.out_template_active,
        out_template_cooldown=args.out_template_cooldown,
        out_template_retired=args.out_template_retired,
        template_feedback_summary_out=args.template_feedback_summary_out,
        run_quality_gate=args.run_quality_gate,
        run_template_feedback=args.run_template_feedback,
        dry_run=args.dry_run,
        max_records=args.max_records,
        verbose=args.verbose,
        fail_on_empty=args.fail_on_empty,
        no_overwrite_on_empty=args.no_overwrite_on_empty,
        allow_empty_output=args.allow_empty_output,
    )
    bridge_summary = result["bridge"]["summary"]
    print(f"Template Lab result bridge mode: {'dry-run' if args.dry_run else 'write'}")
    print(f"Result rows read: {bridge_summary['result_rows_read']}")
    print(f"Rows with candidate_id: {bridge_summary.get('rows_with_candidate_id', bridge_summary.get('rows_enriched_with_candidate_id', 0))}")
    print(f"Rows with template_id: {bridge_summary.get('rows_with_template_id', bridge_summary.get('rows_enriched_with_template_id', 0))}")
    print(f"Rows newly enriched with candidate_id: {bridge_summary.get('rows_newly_enriched_candidate_id', bridge_summary.get('rows_enriched_with_candidate_id', 0))}")
    print(f"Rows newly enriched with template_id: {bridge_summary.get('rows_newly_enriched_template_id', bridge_summary.get('rows_enriched_with_template_id', 0))}")
    print(f"Bridge status distribution: {bridge_summary['bridge_status_distribution']}")
    if result["quality_gate"] is not None:
        print(f"Quality gate decision distribution: {result['quality_gate']['summary']['decision_distribution']}")
    if result["template_feedback"] is not None:
        print(f"Template feedback signal distribution: {result['template_feedback']['summary']['feedback_signal_distribution']}")
    print("WorldQuant API calls: none")
    print("Submit Alpha: not performed")
    if result.get("empty_input_detected"):
        print("Empty input detected: outputs not overwritten" if result.get("outputs_not_overwritten") else "Empty input detected: empty outputs explicitly allowed")
    return int(result.get("exit_code", 0))


def _adjust_template_lab_metric_failure(decision: Mapping[str, Any]) -> dict[str, Any]:
    adjusted = dict(decision)
    original = adjusted.get("original_record")
    if not isinstance(original, Mapping):
        return adjusted
    if original.get("bridge_status") == BRIDGE_SKIPPED_LIMIT:
        adjusted["gate_decision"] = "insufficient_data"
        adjusted["gate_reason"] = original.get("error_type") or original.get("error_message") or "skipped_limit"
        adjusted["is_template_failure"] = False
        adjusted["is_retryable_lifecycle_failure"] = False
        adjusted["hard_gate_passed"] = False
        adjusted["quality_score"] = None
        adjusted["score_components"] = {}
        return adjusted
    if (
        adjusted.get("gate_decision") == "quality_reject"
        and adjusted.get("gate_reason") in METRIC_ONLY_REJECT_REASONS
        and original.get("bridge_status") == "simulated_success"
    ):
        adjusted["is_template_failure"] = False
        adjusted["template_failure_override_reason"] = "template_lab_metric_reject_not_structural"
    return adjusted


def _write_jsonl_atomic(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _temp_path(path)
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False))
            handle.write("\n")
    _backup_existing(path)
    os.replace(tmp, path)


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _temp_path(path)
    try:
        tmp.write_text(text, encoding="utf-8")
        _backup_existing(path)
        os.replace(tmp, path)
    except PermissionError:
        if tmp.exists():
            tmp.unlink()
        _backup_existing(path)
        path.write_text(text, encoding="utf-8")


def _backup_existing(path: Path) -> None:
    if path.exists():
        backup = path.with_name(f"{path.name}.{_backup_tag()}.bak")
        shutil.copy2(path, backup)


def _temp_path(path: Path) -> Path:
    return path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")


def _backup_tag() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")


def _append_counter(lines: list[str], values: Mapping[Any, Any]) -> None:
    if not values:
        lines.append("- None")
        return
    for key, value in values.items():
        lines.append(f"- {key}: {value}")


if __name__ == "__main__":
    sys.exit(main())
