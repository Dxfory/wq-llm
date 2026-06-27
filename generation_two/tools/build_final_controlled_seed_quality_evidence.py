"""Build final evidence for the controlled seed-quality batch.

This sidecar combines the first selected controlled simulation run with the
retry-once run. It performs no WorldQuant API calls, submissions, database
writes, or runtime generation integration.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[2]
EVIDENCE_VERSION = "final_controlled_seed_quality_evidence_v1"

DEFAULTS = {
    "selected_results": ROOT / "generation_two" / "memory" / "controlled_simulation_results_selected.jsonl",
    "retry_results": ROOT / "generation_two" / "memory" / "controlled_simulation_results_retry_once.jsonl",
    "comparison": ROOT / "generation_two" / "reports" / "seed_quality_controlled_comparison_report.json",
    "out_json": ROOT / "generation_two" / "memory" / "final_controlled_seed_quality_evidence.json",
    "out_md": ROOT / "generation_two" / "reports" / "final_controlled_seed_quality_evidence_summary.md",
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


def safe_read_json(path: str | Path) -> Tuple[Optional[Any], Dict[str, Any]]:
    path = Path(path)
    status = _base_status(path)
    if not path.exists():
        status["status"] = "missing"
        return None, status
    text = path.read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        status["status"] = "empty"
        return None, status
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        status["status"] = "malformed"
        status["error"] = str(exc)
        return None, status
    status["status"] = "ok"
    status["record_count"] = 1
    return payload, status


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
    for line_number, line in enumerate(text.splitlines(), start=1):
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
        item.setdefault("_source_line_number", line_number)
        records.append(item)
    status["status"] = "ok"
    status["record_count"] = len(records)
    status["malformed_lines"] = malformed
    status["skipped_lines"] = skipped
    return records, status


def build_final_controlled_seed_quality_evidence(
    *,
    selected_results_path: str | Path,
    retry_results_path: str | Path,
    comparison_path: str | Path,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    selected_rows, selected_status = safe_read_jsonl(selected_results_path)
    retry_rows, retry_status = safe_read_jsonl(retry_results_path)
    comparison_payload, comparison_status = safe_read_json(comparison_path)
    comparison = comparison_payload if isinstance(comparison_payload, dict) else {}
    comparison_by_safe_queue = _index_comparisons(comparison)

    attempts_by_safe_queue: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in sorted(selected_rows, key=_row_sort_key):
        attempt = normalize_attempt(row, run_label="first_selected_run", attempt_index=len(attempts_by_safe_queue[_safe_queue_id(row)]) + 1)
        if attempt["safe_queue_id"]:
            attempts_by_safe_queue[attempt["safe_queue_id"]].append(attempt)
    for row in sorted(retry_rows, key=_row_sort_key):
        attempt = normalize_attempt(row, run_label="retry_once_run", attempt_index=len(attempts_by_safe_queue[_safe_queue_id(row)]) + 1)
        if attempt["safe_queue_id"]:
            attempts_by_safe_queue[attempt["safe_queue_id"]].append(attempt)

    final_records = [
        classify_safe_queue_evidence(
            safe_queue_id=safe_queue_id,
            attempts=attempts,
            comparison=comparison_by_safe_queue.get(safe_queue_id, {}),
        )
        for safe_queue_id, attempts in sorted(attempts_by_safe_queue.items())
    ]
    counts = _summary_counts(final_records)
    reject_list = _reject_list(final_records)
    timeout_final_list = _timeout_final_list(final_records)

    return {
        "generated_at": generated_at(seed),
        "evidence_version": EVIDENCE_VERSION,
        "input_file_status": {
            "selected_results": selected_status,
            "retry_results": retry_status,
            "comparison": comparison_status,
        },
        "counts": counts,
        "final_status_counts": dict(sorted(Counter(item["final_status"] for item in final_records).items())),
        "safe_queue_evidence": final_records,
        "reject_list": reject_list,
        "timeout_final_list": timeout_final_list,
        "recommendation": _recommendation(reject_list, timeout_final_list),
        "risk_warnings": [
            "Evidence-only sidecar; no WorldQuant API, Submit Alpha, database write, or runtime generation action was performed.",
            "Timeout attempts have null metrics and are not scored as zero-quality completed results.",
            "This controlled seed-quality batch is weak evidence and should not be scaled.",
        ],
    }


def normalize_attempt(record: Dict[str, Any], *, run_label: str, attempt_index: int) -> Dict[str, Any]:
    raw_summary = _safe_dict(record.get("raw_result_summary"))
    is_timeout = _is_timeout(record, raw_summary)
    is_completed = str(record.get("simulation_status") or "") == "simulation_succeeded" and not is_timeout and _has_core_metric(record)
    if is_timeout:
        result_status = "timeout"
        metrics = {field: None for field in METRIC_FIELDS}
    elif is_completed:
        result_status = "completed"
        metrics = _metrics(record)
    else:
        result_status = "insufficient"
        metrics = _metrics(record)
    return {
        "attempt_index": attempt_index,
        "run_label": run_label,
        "safe_queue_id": _text(record.get("safe_queue_id")),
        "queue_id": _text(record.get("queue_id")),
        "source_alpha_id": _text(record.get("source_alpha_id")),
        "expression": _text(record.get("expression")),
        "alpha_id": _text(record.get("alpha_id")),
        "simulation_status": _text(record.get("simulation_status")),
        "result_status": result_status,
        "is_completed": is_completed,
        "is_timeout": is_timeout,
        "metrics": metrics,
        "error_message": _text(record.get("error_message")),
        "raw_result_summary": raw_summary,
        "submitted_alpha": bool(record.get("submitted_alpha")) if isinstance(record.get("submitted_alpha"), bool) else False,
        "auto_submit_allowed": bool(record.get("auto_submit_allowed")) if isinstance(record.get("auto_submit_allowed"), bool) else False,
    }


def classify_safe_queue_evidence(
    *,
    safe_queue_id: str,
    attempts: Sequence[Dict[str, Any]],
    comparison: Dict[str, Any],
) -> Dict[str, Any]:
    ordered_attempts = sorted(attempts, key=lambda item: (int(item.get("attempt_index") or 0), str(item.get("run_label") or "")))
    completed_attempts = [item for item in ordered_attempts if item.get("is_completed")]
    timeout_attempts = [item for item in ordered_attempts if item.get("is_timeout")]
    representative = completed_attempts[-1] if completed_attempts else ordered_attempts[-1]
    comparison_classification = str(comparison.get("classification") or "")
    comparison_reasons = [str(reason) for reason in _safe_list(comparison.get("classification_reasons"))]
    reject_reasons = [str(reason) for reason in _safe_list(comparison.get("reject_reasons"))]
    metrics = _safe_dict(representative.get("metrics"))

    if completed_attempts and _negative_sharpe_and_fitness(metrics):
        final_status = "reject_completed_worse"
        reason = "negative_sharpe_and_fitness"
        final_action = "reject"
    elif completed_attempts and comparison_classification == "worse":
        final_status = "reject_completed_worse"
        reason = "comparison_worse"
        final_action = "reject"
    elif completed_attempts and comparison_classification == "improved":
        final_status = "improved"
        reason = "comparison_improved"
        final_action = "keep_for_review"
    elif completed_attempts and comparison_classification == "mixed":
        final_status = "mixed"
        reason = "comparison_mixed"
        final_action = "observe"
    elif timeout_attempts and len(timeout_attempts) == len(ordered_attempts) and _has_retry_once(ordered_attempts):
        final_status = "failed_timeout_final"
        reason = "timeout_after_retry_once"
        final_action = "do_not_retry_automatically"
    else:
        final_status = "insufficient"
        reason = _insufficient_reason(ordered_attempts, comparison_classification)
        final_action = "manual_review"

    return {
        "safe_queue_id": safe_queue_id,
        "queue_id": representative.get("queue_id"),
        "source_alpha_id": representative.get("source_alpha_id"),
        "expression": representative.get("expression"),
        "alpha_id": representative.get("alpha_id"),
        "attempt_count": len(ordered_attempts),
        "completed_attempt_count": len(completed_attempts),
        "timeout_attempt_count": len(timeout_attempts),
        "attempts": ordered_attempts,
        "comparison": _compact_comparison(comparison),
        "comparison_classification": comparison_classification,
        "comparison_reasons": comparison_reasons,
        "final_status": final_status,
        "reason": reason,
        "final_action": final_action,
        "reject_reasons": _dedupe_ordered(reject_reasons + ([reason] if final_action == "reject" else [])),
    }


def render_markdown(evidence: Dict[str, Any]) -> str:
    counts = _safe_dict(evidence.get("counts"))
    recommendation = _safe_dict(evidence.get("recommendation"))
    lines = [
        "# Final Controlled Seed Quality Evidence",
        "",
        "## Verdict",
        "",
        f"- decision: {recommendation.get('decision')}",
        f"- next_recommended_action: {recommendation.get('next_recommended_action')}",
        "- controlled runner works technically, but evidence quality is weak",
        "",
        "## Counts",
        "",
    ]
    for key in (
        "total_safe_queue_ids",
        "completed_count",
        "improved_count",
        "worse_count",
        "final_timeout_count",
        "reject_count",
        "keep_count",
    ):
        lines.append(f"- {key}: {counts.get(key, 0)}")

    lines.extend(["", "## Reject List", ""])
    rejects = evidence.get("reject_list") if isinstance(evidence.get("reject_list"), list) else []
    if rejects:
        for item in rejects:
            lines.append(
                f"- {item.get('safe_queue_id')}: alpha_id={item.get('alpha_id')}, "
                f"reason={item.get('reason')}, expression={item.get('expression')}"
            )
    else:
        lines.append("- None.")

    lines.extend(["", "## Timeout Final List", ""])
    timeout_rows = evidence.get("timeout_final_list") if isinstance(evidence.get("timeout_final_list"), list) else []
    if timeout_rows:
        for item in timeout_rows:
            lines.append(f"- {item.get('safe_queue_id')}: reason={item.get('reason')}, attempts={item.get('attempt_count')}")
    else:
        lines.append("- None.")

    lines.extend(["", "## Recommendations", ""])
    for action in recommendation.get("actions") or []:
        lines.append(f"- {action}")
    lines.extend(["", "## Warnings", ""])
    lines.extend(f"- {warning}" for warning in evidence.get("risk_warnings", []))
    lines.append("")
    return "\n".join(lines)


def write_json(path: str | Path, payload: Dict[str, Any]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_path, out_path)
    return out_path


def write_text(path: str | Path, text: str) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp_path, out_path)
    return out_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build final controlled seed-quality evidence sidecar.")
    parser.add_argument("--selected-results", default=str(DEFAULTS["selected_results"]))
    parser.add_argument("--retry-results", default=str(DEFAULTS["retry_results"]))
    parser.add_argument("--comparison", default=str(DEFAULTS["comparison"]))
    parser.add_argument("--out-json", default=str(DEFAULTS["out_json"]))
    parser.add_argument("--out-md", default=str(DEFAULTS["out_md"]))
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)

    evidence = build_final_controlled_seed_quality_evidence(
        selected_results_path=args.selected_results,
        retry_results_path=args.retry_results,
        comparison_path=args.comparison,
        seed=args.seed,
    )
    write_json(args.out_json, evidence)
    write_text(args.out_md, render_markdown(evidence))
    counts = evidence["counts"]
    print(f"Final controlled seed-quality evidence written: {args.out_json}")
    print(f"Final controlled seed-quality summary written: {args.out_md}")
    print(f"Total safe_queue_ids: {counts['total_safe_queue_ids']}")
    print(f"Completed count: {counts['completed_count']}")
    print(f"Reject count: {counts['reject_count']}")
    print(f"Final timeout count: {counts['final_timeout_count']}")
    print(f"Next recommended action: {evidence['recommendation']['next_recommended_action']}")
    return 0


def generated_at(seed: Optional[int]) -> str:
    if seed is not None:
        return "1970-01-01T00:00:00+00:00"
    return datetime.now(timezone.utc).isoformat()


def _index_comparisons(comparison: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    indexed: Dict[str, Dict[str, Any]] = {}
    for item in _safe_list(comparison.get("comparisons")):
        if not isinstance(item, dict):
            continue
        safe_queue_id = _text(item.get("safe_queue_id"))
        if safe_queue_id and safe_queue_id not in indexed:
            indexed[safe_queue_id] = item
    return indexed


def _compact_comparison(comparison: Dict[str, Any]) -> Dict[str, Any]:
    if not comparison:
        return {}
    return {
        "classification": comparison.get("classification"),
        "classification_reasons": _safe_list(comparison.get("classification_reasons")),
        "recommendation": comparison.get("recommendation"),
        "reject_reasons": _safe_list(comparison.get("reject_reasons")),
        "baseline": _safe_dict(comparison.get("baseline")),
        "variant": _safe_dict(comparison.get("variant")),
    }


def _summary_counts(final_records: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    return {
        "total_safe_queue_ids": len(final_records),
        "completed_count": sum(1 for item in final_records if item.get("completed_attempt_count", 0) > 0),
        "improved_count": sum(1 for item in final_records if item.get("final_status") == "improved"),
        "worse_count": sum(1 for item in final_records if item.get("final_status") == "reject_completed_worse"),
        "final_timeout_count": sum(1 for item in final_records if item.get("final_status") == "failed_timeout_final"),
        "reject_count": sum(1 for item in final_records if item.get("final_action") == "reject"),
        "keep_count": sum(1 for item in final_records if item.get("final_action") == "keep_for_review"),
    }


def _reject_list(final_records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rejects = [item for item in final_records if item.get("final_action") == "reject"]
    return [
        {
            "safe_queue_id": item.get("safe_queue_id"),
            "queue_id": item.get("queue_id"),
            "source_alpha_id": item.get("source_alpha_id"),
            "alpha_id": item.get("alpha_id"),
            "expression": item.get("expression"),
            "final_status": item.get("final_status"),
            "reason": item.get("reason"),
            "reject_reasons": item.get("reject_reasons"),
        }
        for item in sorted(rejects, key=lambda row: str(row.get("safe_queue_id") or ""))
    ]


def _timeout_final_list(final_records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    timeout_rows = [item for item in final_records if item.get("final_status") == "failed_timeout_final"]
    return [
        {
            "safe_queue_id": item.get("safe_queue_id"),
            "queue_id": item.get("queue_id"),
            "source_alpha_id": item.get("source_alpha_id"),
            "expression": item.get("expression"),
            "reason": item.get("reason"),
            "attempt_count": item.get("attempt_count"),
            "final_action": item.get("final_action"),
        }
        for item in sorted(timeout_rows, key=lambda row: str(row.get("safe_queue_id") or ""))
    ]


def _recommendation(reject_list: Sequence[Dict[str, Any]], timeout_final_list: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "decision": "do_not_scale_seed_quality_batch",
        "next_recommended_action": "semantic_validator_and_new_candidate_pool",
        "actions": [
            "do_not_scale_seed_quality_batch",
            "reject mdl140_qes_sinc_comp ts_rank variants from this batch",
            "pause A1go6jEd semantic-risk group",
            "do not retry timeout rows again automatically",
            "controlled runner works technically, but evidence quality is weak",
            "next recommended action: semantic_validator_and_new_candidate_pool",
        ],
        "auto_submission_allowed": False,
        "auto_retry_timeout_rows": False,
        "scale_seed_quality_batch": False,
        "reject_safe_queue_ids": [str(item.get("safe_queue_id")) for item in reject_list if item.get("safe_queue_id")],
        "timeout_final_safe_queue_ids": [str(item.get("safe_queue_id")) for item in timeout_final_list if item.get("safe_queue_id")],
    }


def _insufficient_reason(attempts: Sequence[Dict[str, Any]], comparison_classification: str) -> str:
    if not attempts:
        return "missing_attempts"
    if comparison_classification:
        return f"comparison_{comparison_classification}_without_final_rule"
    if any(item.get("is_timeout") for item in attempts):
        return "timeout_without_retry_once_completion"
    return "insufficient_completed_evidence"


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


def _has_retry_once(attempts: Sequence[Dict[str, Any]]) -> bool:
    return any(str(item.get("run_label") or "") == "retry_once_run" for item in attempts)


def _metrics(record: Dict[str, Any]) -> Dict[str, Optional[float]]:
    return {field: _number(record.get(field)) for field in METRIC_FIELDS}


def _negative_sharpe_and_fitness(metrics: Dict[str, Any]) -> bool:
    sharpe = _number(metrics.get("sharpe"))
    fitness = _number(metrics.get("fitness"))
    return sharpe is not None and fitness is not None and sharpe < 0 and fitness < 0


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_dict(value: Any) -> Dict[str, Any]:
    return dict(value) if isinstance(value, dict) else {}


def _safe_list(value: Any) -> List[Any]:
    return list(value) if isinstance(value, list) else []


def _safe_queue_id(record: Dict[str, Any]) -> str:
    return _text(record.get("safe_queue_id"))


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


def _dedupe_ordered(values: Sequence[str]) -> List[str]:
    seen: set[str] = set()
    output: List[str] = []
    for value in values:
        if not value or value in seen:
            continue
        seen.add(value)
        output.append(value)
    return output


if __name__ == "__main__":
    raise SystemExit(main())
