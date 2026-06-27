"""Compare controlled seed-quality simulation results against RA baselines.

This sidecar consumes normalized controlled results and RA quality scores, then
writes a comparison report. It performs no API calls, submissions, database
writes, or runtime generation integration.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[2]
DEFAULTS = {
    "results": ROOT / "generation_two" / "memory" / "seed_quality_results_from_controlled.jsonl",
    "quality": ROOT / "generation_two" / "memory" / "ra_quality_scores.jsonl",
    "out_json": ROOT / "generation_two" / "reports" / "seed_quality_controlled_comparison_report.json",
    "out_md": ROOT / "generation_two" / "reports" / "seed_quality_controlled_comparison_summary.md",
}

METRIC_FIELDS = (
    "sharpe",
    "fitness",
    "returns",
    "turnover",
    "drawdown",
    "margin",
)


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
    for line_number, line in enumerate(text.splitlines(), start=1):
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
        item.setdefault("_source_line_number", line_number)
        records.append(item)
    status["status"] = "ok"
    status["record_count"] = len(records)
    status["malformed_lines"] = malformed
    status["skipped_lines"] = malformed
    return records, status


def compare_controlled_results(
    *,
    results_path: str | Path,
    quality_path: str | Path,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    results, result_status = safe_read_jsonl(results_path)
    quality_records, quality_status = safe_read_jsonl(quality_path)
    quality_index = _index_quality_records(quality_records)
    comparisons = [
        compare_result(record, quality_index=quality_index)
        for record in sorted(results, key=_row_sort_key)
    ]
    counts = Counter(item["classification"] for item in comparisons)
    reject_list = _reject_list(comparisons)
    retry_rows = _retry_rows(comparisons)
    report = {
        "generated_at": generated_at(seed),
        "input_file_status": {"results": result_status, "quality": quality_status},
        "total_rows": len(results),
        "completed_count": sum(1 for item in comparisons if item["is_completed"]),
        "timeout_count": counts.get("failed_timeout_retry_once", 0),
        "improved_count": counts.get("improved", 0),
        "worse_count": counts.get("worse", 0),
        "mixed_count": counts.get("mixed", 0),
        "insufficient_count": counts.get("insufficient", 0),
        "retry_count": len(retry_rows),
        "classification_counts": dict(sorted(counts.items())),
        "comparisons": comparisons,
        "reject_list": reject_list,
        "retry_recommendations": retry_rows,
        "risk_warnings": [
            "Sidecar comparison only; no WorldQuant API, submission, database, or runtime generation action was performed.",
            "simulation_stale_timeout rows are recommended for one retry only and are not scored as zero-quality completed results.",
            "Completed variants with negative Sharpe and negative Fitness are rejected for seed-quality promotion.",
        ],
    }
    return report


def compare_result(record: Dict[str, Any], *, quality_index: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    result_status = str(record.get("result_status") or "")
    metrics = record.get("metrics") if isinstance(record.get("metrics"), dict) else {}
    source_alpha_id = str(record.get("source_alpha_id") or "")
    baseline_record = quality_index.get(source_alpha_id)
    baseline = _baseline_metrics(baseline_record)
    variant = _variant_metrics(metrics)
    is_completed = bool(record.get("is_completed")) and result_status == "completed"
    reasons: List[str] = []
    recommendation = "observe"

    if result_status == "retry_later_once":
        classification = "failed_timeout_retry_once"
        reasons.append("simulation_stale_timeout_retry_once")
        recommendation = "retry_once"
    elif not is_completed:
        classification = "insufficient"
        reasons.append("not_completed")
        recommendation = "manual_review"
    elif baseline_record is None:
        classification = "insufficient"
        reasons.append("missing_baseline_for_source_alpha_id")
        recommendation = "manual_review"
    elif baseline["sharpe"] is None and baseline["fitness"] is None:
        classification = "insufficient"
        reasons.append("missing_baseline_sharpe_and_fitness")
        recommendation = "manual_review"
    else:
        flags = _improvement_flags(variant, baseline)
        positive_flags = sum(1 for value in flags.values() if value is True)
        negative_flags = sum(1 for value in flags.values() if value is False)
        if flags["sharpe_improved"] is True and flags["fitness_improved"] is True and negative_flags == 0:
            classification = "improved"
            reasons.append("sharpe_and_fitness_improved")
            recommendation = "keep_for_review"
        elif flags["sharpe_improved"] is False and flags["fitness_improved"] is False:
            classification = "worse"
            reasons.append("sharpe_and_fitness_worse")
            recommendation = "reject" if _negative_sharpe_and_fitness(variant) else "avoid_promotion"
        elif positive_flags > 0 and negative_flags > 0:
            classification = "mixed"
            reasons.append("mixed_metric_changes")
            recommendation = "observe"
        elif positive_flags > 0:
            classification = "mixed"
            reasons.append("partial_improvement")
            recommendation = "observe"
        else:
            classification = "insufficient"
            reasons.append("not_enough_comparable_metrics")
            recommendation = "manual_review"

    flags = _improvement_flags(variant, baseline)
    reject_reasons: List[str] = []
    if is_completed and _negative_sharpe_and_fitness(variant):
        reject_reasons.append("negative_sharpe_and_fitness")
        recommendation = "reject"

    return {
        "safe_queue_id": record.get("safe_queue_id"),
        "queue_id": record.get("queue_id"),
        "source_alpha_id": source_alpha_id,
        "expression": record.get("expression"),
        "alpha_id": record.get("alpha_id"),
        "result_status": result_status,
        "simulation_status": record.get("simulation_status"),
        "is_completed": is_completed,
        "baseline_found": baseline_record is not None,
        "baseline": baseline,
        "variant": variant,
        "improvement_flags": flags,
        "classification": classification,
        "classification_reasons": reasons,
        "recommendation": recommendation,
        "retry_recommendation": record.get("retry_recommendation") or "none",
        "retry_limit": _int(record.get("retry_limit"), 0),
        "reject_reasons": reject_reasons,
        "error_message": record.get("error_message") or "",
        "raw_result_summary": record.get("raw_result_summary") if isinstance(record.get("raw_result_summary"), dict) else {},
    }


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


def render_markdown(report: Dict[str, Any]) -> str:
    lines = [
        "# Seed Quality Controlled Comparison Summary",
        "",
        "## Counts",
        "",
        f"- total_rows: {report.get('total_rows', 0)}",
        f"- completed_count: {report.get('completed_count', 0)}",
        f"- timeout_count: {report.get('timeout_count', 0)}",
        f"- improved_count: {report.get('improved_count', 0)}",
        f"- worse_count: {report.get('worse_count', 0)}",
        f"- mixed_count: {report.get('mixed_count', 0)}",
        f"- insufficient_count: {report.get('insufficient_count', 0)}",
        f"- retry_count: {report.get('retry_count', 0)}",
        "",
        "## Reject List",
        "",
    ]
    reject_list = report.get("reject_list") or []
    if reject_list:
        for item in reject_list:
            lines.append(
                f"- {item.get('safe_queue_id')}: alpha_id={item.get('alpha_id')}, "
                f"sharpe={item.get('sharpe')}, fitness={item.get('fitness')}, reasons={', '.join(item.get('reject_reasons') or [])}"
            )
    else:
        lines.append("- None.")
    lines.extend(["", "## Retry Recommendations", ""])
    retries = report.get("retry_recommendations") or []
    if retries:
        for item in retries:
            lines.append(f"- {item.get('safe_queue_id')}: retry_once; error={item.get('error_message')}")
    else:
        lines.append("- None.")
    lines.extend(["", "## Warnings", ""])
    lines.extend(f"- {warning}" for warning in report.get("risk_warnings", []))
    lines.append("")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Compare controlled seed-quality results against RA quality baselines.")
    parser.add_argument("--results", default=str(DEFAULTS["results"]))
    parser.add_argument("--quality", default=str(DEFAULTS["quality"]))
    parser.add_argument("--out-json", default=str(DEFAULTS["out_json"]))
    parser.add_argument("--out-md", default=str(DEFAULTS["out_md"]))
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)

    report = compare_controlled_results(results_path=args.results, quality_path=args.quality, seed=args.seed)
    write_json(args.out_json, report)
    write_text(args.out_md, render_markdown(report))
    print(f"Seed quality controlled comparison report written: {args.out_json}")
    print(f"Seed quality controlled comparison summary written: {args.out_md}")
    print(f"Completed rows: {report['completed_count']}")
    print(f"Timeout rows: {report['timeout_count']}")
    print(f"Improved count: {report['improved_count']}")
    print(f"Worse count: {report['worse_count']}")
    print(f"Retry count: {report['retry_count']}")
    return 0


def generated_at(seed: Optional[int]) -> str:
    if seed is not None:
        return "1970-01-01T00:00:00+00:00"
    return datetime.now(timezone.utc).isoformat()


def _index_quality_records(records: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    indexed: Dict[str, Dict[str, Any]] = {}
    for record in records:
        alpha_id = str(record.get("alpha_id") or "")
        if not alpha_id or alpha_id in indexed:
            continue
        indexed[alpha_id] = record
    return indexed


def _baseline_metrics(record: Optional[Dict[str, Any]]) -> Dict[str, Optional[float]]:
    if not isinstance(record, dict):
        return {field: None for field in METRIC_FIELDS}
    return {field: _number(record.get(field)) for field in METRIC_FIELDS}


def _variant_metrics(metrics: Dict[str, Any]) -> Dict[str, Optional[float]]:
    return {field: _number(metrics.get(field)) for field in METRIC_FIELDS}


def _improvement_flags(variant: Dict[str, Optional[float]], baseline: Dict[str, Optional[float]]) -> Dict[str, Optional[bool]]:
    return {
        "sharpe_improved": _greater(variant.get("sharpe"), baseline.get("sharpe")),
        "fitness_improved": _greater(variant.get("fitness"), baseline.get("fitness")),
        "returns_improved": _greater(variant.get("returns"), baseline.get("returns")),
        "turnover_improved": _turnover_improved(variant.get("turnover"), baseline.get("turnover")),
        "drawdown_improved": _lower_nonnegative(variant.get("drawdown"), baseline.get("drawdown")),
        "margin_improved": _greater(variant.get("margin"), baseline.get("margin")),
    }


def _greater(variant: Optional[float], baseline: Optional[float]) -> Optional[bool]:
    if variant is None or baseline is None:
        return None
    return variant > baseline


def _lower_nonnegative(variant: Optional[float], baseline: Optional[float]) -> Optional[bool]:
    if variant is None or baseline is None:
        return None
    if variant < 0:
        return False
    return variant < baseline


def _turnover_improved(variant: Optional[float], baseline: Optional[float]) -> Optional[bool]:
    if variant is None or baseline is None:
        return None
    if variant < 0.005 or variant > 0.8:
        return False
    if baseline > 0.8 and variant <= 0.8:
        return True
    return variant <= baseline * 1.1


def _negative_sharpe_and_fitness(variant: Dict[str, Optional[float]]) -> bool:
    sharpe = variant.get("sharpe")
    fitness = variant.get("fitness")
    return sharpe is not None and fitness is not None and sharpe < 0 and fitness < 0


def _reject_list(comparisons: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rejects = [item for item in comparisons if item.get("recommendation") == "reject"]
    return [
        {
            "safe_queue_id": item.get("safe_queue_id"),
            "queue_id": item.get("queue_id"),
            "source_alpha_id": item.get("source_alpha_id"),
            "alpha_id": item.get("alpha_id"),
            "expression": item.get("expression"),
            "classification": item.get("classification"),
            "sharpe": item.get("variant", {}).get("sharpe"),
            "fitness": item.get("variant", {}).get("fitness"),
            "reject_reasons": item.get("reject_reasons"),
        }
        for item in sorted(rejects, key=lambda item: (str(item.get("safe_queue_id") or ""), str(item.get("alpha_id") or "")))
    ]


def _retry_rows(comparisons: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    retries = [item for item in comparisons if item.get("classification") == "failed_timeout_retry_once"]
    return [
        {
            "safe_queue_id": item.get("safe_queue_id"),
            "queue_id": item.get("queue_id"),
            "source_alpha_id": item.get("source_alpha_id"),
            "expression": item.get("expression"),
            "retry_recommendation": "retry_once",
            "retry_limit": 1,
            "error_message": item.get("error_message"),
        }
        for item in sorted(retries, key=lambda item: str(item.get("safe_queue_id") or ""))
    ]


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _int(value: Any, default: int) -> int:
    if isinstance(value, bool) or value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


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


if __name__ == "__main__":
    raise SystemExit(main())
