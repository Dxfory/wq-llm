"""Build evidence memory from manually simulated settings variant results.

This is a sidecar-only evidence tool. It reads manual result artifacts and
comparison output, then writes conservative recommendations for future review.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[2]
EVIDENCE_VERSION = "settings_variant_experiment_evidence_v1"

DEFAULTS = {
    "results": ROOT / "generation_two" / "memory" / "settings_variant_results_filled.jsonl",
    "comparison": ROOT / "generation_two" / "reports" / "settings_variant_comparison_report.json",
    "out": ROOT / "generation_two" / "memory" / "settings_variant_evidence.json",
    "summary_out": ROOT / "generation_two" / "reports" / "settings_variant_evidence_summary.md",
}

FIELD_TOKEN_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
INVALID_FIELD_RE = re.compile(r"invalid\s+field[^:]*:\s*([A-Za-z_][A-Za-z0-9_]*)", re.IGNORECASE)

EXPRESSION_OPERATORS = {
    "abs",
    "add",
    "and",
    "divide",
    "greater",
    "if_else",
    "less",
    "log",
    "max",
    "min",
    "multiply",
    "normalize",
    "or",
    "rank",
    "scale",
    "signed_power",
    "sqrt",
    "subtract",
    "ts_arg_max",
    "ts_arg_min",
    "ts_corr",
    "ts_covariance",
    "ts_delta",
    "ts_max",
    "ts_mean",
    "ts_min",
    "ts_rank",
    "ts_regression",
    "ts_std_dev",
    "ts_sum",
    "ts_zscore",
    "winsorize",
    "zscore",
}

FIELD_FAMILY_RULES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("esg_policy", ("anti_pollution_policy",)),
    ("earnings_surprise", ("pred_surps", "surprise")),
    ("actual_value_fundamental", ("anl14", "actual")),
    ("analyst_quarterly_forecast", ("anl10_cpsfq",)),
    ("analyst_yearly_forecast", ("anl10_cpsfy",)),
    ("model_qes_score", ("mdl", "model", "qes", "sinc", "predict")),
    ("quality_profitability", ("cashflow", "accrual", "profit", "margin", "cfps")),
    ("annual_fundamental", ("annual", "fnd")),
    ("price_volume", ("close", "open", "high", "low", "volume", "vwap", "return")),
)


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
    for line in text.splitlines():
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
        records.append(item)
    status["status"] = "ok"
    status["record_count"] = len(records)
    status["malformed_lines"] = malformed
    status["skipped_lines"] = skipped
    return records, status


def build_settings_variant_evidence(
    *,
    results_path: str | Path,
    comparison_path: str | Path,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    results, results_status = safe_read_jsonl(results_path)
    comparison_payload, comparison_status = safe_read_json(comparison_path)
    comparison = comparison_payload if isinstance(comparison_payload, dict) else {}
    comparisons = [item for item in _safe_list(comparison.get("comparisons")) if isinstance(item, dict)]

    counts = _counts(comparison, comparisons, results)
    improved_ratio = counts["improved_count"] / counts["completed_rows"] if counts["completed_rows"] else 0.0
    experiment_status = _experiment_status(counts, improved_ratio, comparison_status)
    overall_verdict = _overall_verdict(counts, experiment_status)

    result_by_queue = {str(row.get("queue_id")): row for row in results if row.get("queue_id")}
    best_variants = _best_variants(comparison, comparisons, result_by_queue)
    variants_to_reject = _variants_to_reject(comparison, comparisons, result_by_queue)
    keep_patterns = _keep_patterns(comparison, comparisons)
    reject_patterns = _reject_patterns(comparisons)
    invalid_fields = _invalid_fields(results, comparisons)
    field_family_outcomes = _field_family_outcomes(results, comparisons)
    generation_policy_recommendations = _generation_policy_recommendations(
        counts=counts,
        improved_ratio=improved_ratio,
        best_variants=best_variants,
        invalid_fields=invalid_fields,
    )

    return {
        "generated_at": generated_at(seed),
        "evidence_version": EVIDENCE_VERSION,
        "input_file_status": {
            "results": results_status,
            "comparison": comparison_status,
        },
        "experiment_status": experiment_status,
        "overall_verdict": overall_verdict,
        "recommended_action": _recommended_action(best_variants),
        "counts": counts,
        "improved_ratio_completed": round(improved_ratio, 6),
        "keep_patterns": keep_patterns,
        "reject_patterns": reject_patterns,
        "helpful_settings_patterns": keep_patterns,
        "harmful_settings_patterns": reject_patterns,
        "invalid_fields": invalid_fields,
        "best_variants": best_variants,
        "variants_to_reject": variants_to_reject,
        "field_family_outcomes": field_family_outcomes,
        "field_families_with_poor_outcomes": [
            item for item in field_family_outcomes if item.get("recommendation") == "reduce_or_review"
        ],
        "generation_policy_recommendations": generation_policy_recommendations,
        "risk_warnings": [
            "Evidence-only sidecar; no API, submission, simulation, database, or runtime generation action was performed.",
            "This settings experiment was mostly unsuccessful and should not be used to scale settings variants.",
            "Do not enable Step 12 or controlled generation integration from this experiment alone.",
        ],
    }


def render_markdown(evidence: Dict[str, Any]) -> str:
    counts = evidence.get("counts") if isinstance(evidence.get("counts"), dict) else {}
    best = evidence.get("best_variants") if isinstance(evidence.get("best_variants"), list) else []
    keep_patterns = evidence.get("keep_patterns") if isinstance(evidence.get("keep_patterns"), list) else []
    reject_patterns = evidence.get("reject_patterns") if isinstance(evidence.get("reject_patterns"), list) else []
    invalid_fields = evidence.get("invalid_fields") if isinstance(evidence.get("invalid_fields"), list) else []

    retained = ", ".join(str(item.get("queue_id")) for item in best if item.get("queue_id")) or "None"
    lines = [
        "# Settings Variant Experiment Evidence",
        "",
        "## Verdict",
        "",
        f"- experiment_status: {evidence.get('experiment_status')}",
        f"- overall_verdict: {evidence.get('overall_verdict')}",
        f"- recommended_action: {evidence.get('recommended_action')}",
        "- This settings experiment was mostly unsuccessful.",
        f"- Only {retained} should be retained, and only as observe_or_light_mutation evidence.",
        "- Do not submit automatically.",
        "- Do not scale settings variants yet.",
        "- Next recommended step is correlation proxy / seed quality improvement.",
        "",
        "## Counts",
        "",
        f"- total_rows: {counts.get('total_rows', 0)}",
        f"- completed_rows: {counts.get('completed_rows', 0)}",
        f"- improved_count: {counts.get('improved_count', 0)}",
        f"- mixed_count: {counts.get('mixed_count', 0)}",
        f"- worse_count: {counts.get('worse_count', 0)}",
        f"- failed_or_insufficient_count: {counts.get('failed_or_insufficient_count', 0)}",
        "",
        "## Keep Patterns",
        "",
    ]
    lines.extend(_pattern_markdown_lines(keep_patterns, "support_level"))
    lines.extend(["", "## Reject Patterns", ""])
    lines.extend(_pattern_markdown_lines(reject_patterns, "reject_reason"))
    lines.extend(["", "## Best Variants", ""])
    lines.extend(_variant_markdown_lines(best))
    lines.extend(["", "## Invalid Fields", ""])
    if invalid_fields:
        lines.extend(
            f"- {item.get('field')}: count={item.get('count')}, queues={', '.join(item.get('queue_ids', []))}"
            for item in invalid_fields
        )
    else:
        lines.append("- None.")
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
    parser = argparse.ArgumentParser(description="Build settings variant experiment evidence sidecar.")
    parser.add_argument("--results", default=str(DEFAULTS["results"]))
    parser.add_argument("--comparison", default=str(DEFAULTS["comparison"]))
    parser.add_argument("--out", default=str(DEFAULTS["out"]))
    parser.add_argument("--summary-out", default=str(DEFAULTS["summary_out"]))
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)

    evidence = build_settings_variant_evidence(
        results_path=args.results,
        comparison_path=args.comparison,
        seed=args.seed,
    )
    write_json(args.out, evidence)
    write_text(args.summary_out, render_markdown(evidence))
    print(f"Settings variant evidence written: {args.out}")
    print(f"Settings variant evidence summary written: {args.summary_out}")
    print(f"Experiment status: {evidence['experiment_status']}")
    print(f"Overall verdict: {evidence['overall_verdict']}")
    return 0


def generated_at(seed: Optional[int]) -> str:
    if seed is not None:
        return "1970-01-01T00:00:00+00:00"
    return datetime.now(timezone.utc).isoformat()


def _counts(
    comparison: Dict[str, Any],
    comparisons: Sequence[Dict[str, Any]],
    results: Sequence[Dict[str, Any]],
) -> Dict[str, int]:
    classification_counts = Counter(str(item.get("classification") or "") for item in comparisons)
    failed_count = sum(1 for row in results if str(row.get("variant_status") or "").lower() == "failed")
    total_rows = _int(comparison.get("total_rows"))
    if total_rows is None:
        total_rows = len(results) if results else len(comparisons)
    completed_rows = _int(comparison.get("completed_rows"))
    if completed_rows is None:
        completed_rows = sum(1 for item in comparisons if item.get("is_completed"))
    improved_count = _int(comparison.get("improved_count"))
    mixed_count = _int(comparison.get("mixed_count"))
    worse_count = _int(comparison.get("worse_count"))
    insufficient_count = _int(comparison.get("insufficient_count"))
    if improved_count is None:
        improved_count = classification_counts.get("improved", 0)
    if mixed_count is None:
        mixed_count = classification_counts.get("mixed", 0)
    if worse_count is None:
        worse_count = classification_counts.get("worse", 0)
    if insufficient_count is None:
        insufficient_count = classification_counts.get("insufficient_data", 0)
    return {
        "total_rows": int(total_rows or 0),
        "completed_rows": int(completed_rows or 0),
        "improved_count": int(improved_count or 0),
        "mixed_count": int(mixed_count or 0),
        "worse_count": int(worse_count or 0),
        "insufficient_count": int(insufficient_count or 0),
        "failed_count": int(failed_count),
        "failed_or_insufficient_count": int((insufficient_count or 0) + failed_count),
    }


def _experiment_status(counts: Dict[str, int], improved_ratio: float, comparison_status: Dict[str, Any]) -> str:
    if comparison_status.get("status") != "ok":
        return "insufficient"
    if counts["completed_rows"] <= 0:
        return "insufficient"
    if improved_ratio < 0.25:
        return "weak"
    if counts["improved_count"] <= 1:
        return "weak"
    return "promising_limited"


def _overall_verdict(counts: Dict[str, int], experiment_status: str) -> str:
    if experiment_status == "insufficient":
        return "insufficient_evidence"
    if experiment_status == "weak" and counts["worse_count"] >= counts["improved_count"]:
        return "mostly_unsuccessful"
    if experiment_status == "weak":
        return "weak_positive_signal_do_not_scale"
    return "limited_positive_signal_requires_more_evidence"


def _best_variants(
    comparison: Dict[str, Any],
    comparisons: Sequence[Dict[str, Any]],
    result_by_queue: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    raw_best = [item for item in _safe_list(comparison.get("best_variants")) if isinstance(item, dict)]
    if not raw_best:
        raw_best = [item for item in comparisons if item.get("classification") == "improved"]
    ranked = sorted(
        raw_best,
        key=lambda item: (
            -(_number(item.get("variant_sharpe") or _safe_dict(item.get("variant")).get("sharpe")) or 0.0),
            -(_number(item.get("variant_fitness") or _safe_dict(item.get("variant")).get("fitness")) or 0.0),
            str(item.get("queue_id") or ""),
        ),
    )
    return [_compact_variant(item, result_by_queue, keep=True) for item in ranked[:10]]


def _variants_to_reject(
    comparison: Dict[str, Any],
    comparisons: Sequence[Dict[str, Any]],
    result_by_queue: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    rejected = [item for item in comparisons if item.get("classification") != "improved"]
    if not rejected:
        rejected = [item for item in _safe_list(comparison.get("variants_to_reject")) if isinstance(item, dict)]
    ranked = sorted(rejected, key=lambda item: (str(item.get("queue_id") or ""), str(item.get("alpha_id") or "")))
    return [_compact_variant(item, result_by_queue, keep=False) for item in ranked]


def _compact_variant(item: Dict[str, Any], result_by_queue: Dict[str, Dict[str, Any]], *, keep: bool) -> Dict[str, Any]:
    queue_id = str(item.get("queue_id") or "")
    row = result_by_queue.get(queue_id, {})
    variant = _safe_dict(item.get("variant"))
    baseline = _safe_dict(item.get("baseline"))
    classification = str(item.get("classification") or row.get("variant_status") or "")
    action = "observe_or_light_mutation" if keep else _reject_action(classification, row)
    return {
        "queue_id": item.get("queue_id") or row.get("queue_id"),
        "alpha_id": item.get("alpha_id") or row.get("alpha_id"),
        "source_run_plan_id": item.get("source_run_plan_id") or row.get("source_run_plan_id"),
        "classification": classification,
        "recommended_action": action,
        "variant_sharpe": _number(item.get("variant_sharpe") or variant.get("sharpe") or row.get("variant_sharpe")),
        "variant_fitness": _number(item.get("variant_fitness") or variant.get("fitness") or row.get("variant_fitness")),
        "baseline_sharpe": _number(baseline.get("sharpe") or row.get("baseline_sharpe")),
        "baseline_fitness": _number(baseline.get("fitness") or row.get("baseline_fitness")),
        "proposed_settings": _safe_dict(item.get("proposed_settings") or row.get("proposed_settings")),
        "manual_notes": item.get("manual_notes") or row.get("manual_notes") or "",
    }


def _reject_action(classification: str, row: Dict[str, Any]) -> str:
    notes = str(row.get("manual_notes") or "").lower()
    if "invalid field" in notes or str(row.get("variant_status") or "").lower() == "failed":
        return "reject_invalid_field_or_failed_variant"
    if classification == "mixed":
        return "do_not_retain_mixed_variant"
    if classification == "insufficient_data":
        return "reject_insufficient_evidence"
    return "reject_worse_variant"


def _keep_patterns(comparison: Dict[str, Any], comparisons: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    patterns: List[Dict[str, Any]] = []
    for item in _safe_list(comparison.get("settings_patterns_that_helped")):
        if isinstance(item, dict):
            pattern = str(item.get("settings_pattern") or "")
            if pattern:
                patterns.append(
                    {
                        "settings_pattern": pattern,
                        "improved_count": int(_number(item.get("improved_count")) or 0),
                        "queue_ids": _queue_ids_for_pattern(comparisons, pattern, {"improved"}),
                        "support_level": "weak_single_variant" if int(_number(item.get("improved_count")) or 0) <= 1 else "limited",
                        "recommended_action": "observe_or_light_mutation",
                    }
                )
    if patterns:
        return patterns
    counter: Counter[str] = Counter()
    for item in comparisons:
        if item.get("classification") != "improved":
            continue
        counter[_settings_key(_safe_dict(item.get("proposed_settings")))] += 1
    return [
        {
            "settings_pattern": key,
            "improved_count": counter[key],
            "queue_ids": _queue_ids_for_pattern(comparisons, key, {"improved"}),
            "support_level": "weak_single_variant" if counter[key] <= 1 else "limited",
            "recommended_action": "observe_or_light_mutation",
        }
        for key in sorted(counter, key=lambda value: (-counter[value], value))
    ]


def _reject_patterns(comparisons: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    buckets: Dict[str, Dict[str, Any]] = {}
    for item in comparisons:
        classification = str(item.get("classification") or "unknown")
        if classification == "improved":
            continue
        key = _settings_key(_safe_dict(item.get("proposed_settings")))
        bucket = buckets.setdefault(
            key,
            {
                "settings_pattern": key,
                "worse_count": 0,
                "mixed_count": 0,
                "insufficient_count": 0,
                "queue_ids": [],
                "reject_reason": "non_improving_setting_variant",
                "recommended_action": "do_not_scale_or_auto_submit",
            },
        )
        if classification == "worse":
            bucket["worse_count"] += 1
        elif classification == "mixed":
            bucket["mixed_count"] += 1
        else:
            bucket["insufficient_count"] += 1
        if item.get("queue_id"):
            bucket["queue_ids"].append(str(item["queue_id"]))
    return sorted(
        buckets.values(),
        key=lambda item: (
            -(item["worse_count"] + item["mixed_count"] + item["insufficient_count"]),
            item["settings_pattern"],
        ),
    )


def _invalid_fields(results: Sequence[Dict[str, Any]], comparisons: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    field_to_rows: Dict[str, Dict[str, set[str]]] = defaultdict(lambda: {"queue_ids": set(), "alpha_ids": set()})
    rows: List[Dict[str, Any]] = list(results)
    rows.extend({"queue_id": item.get("queue_id"), "alpha_id": item.get("alpha_id"), "manual_notes": item.get("manual_notes")} for item in comparisons)
    for row in rows:
        notes = str(row.get("manual_notes") or "")
        for field in INVALID_FIELD_RE.findall(notes):
            field_to_rows[field]["queue_ids"].add(str(row.get("queue_id") or ""))
            field_to_rows[field]["alpha_ids"].add(str(row.get("alpha_id") or ""))
    return [
        {
            "field": field,
            "count": len({queue for queue in values["queue_ids"] if queue}),
            "queue_ids": sorted(queue for queue in values["queue_ids"] if queue),
            "alpha_ids": sorted(alpha for alpha in values["alpha_ids"] if alpha),
            "recommended_action": "exclude_from_future_settings_variant_inputs_until_field_availability_is_verified",
        }
        for field, values in sorted(field_to_rows.items())
    ]


def _field_family_outcomes(results: Sequence[Dict[str, Any]], comparisons: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    classification_by_queue = {str(item.get("queue_id")): str(item.get("classification") or "") for item in comparisons if item.get("queue_id")}
    outcomes: Dict[str, Counter[str]] = defaultdict(Counter)
    for row in results:
        fields = _extract_fields(str(row.get("expression") or row.get("template") or ""))
        family = _primary_field_family(fields) if fields else "unknown"
        classification = classification_by_queue.get(str(row.get("queue_id") or ""), _classification_from_row(row))
        outcomes[family]["total_count"] += 1
        if classification:
            outcomes[family][f"{classification}_count"] += 1
        if str(row.get("variant_status") or "").lower() == "failed":
            outcomes[family]["failed_count"] += 1
    records = []
    for family, counts in sorted(outcomes.items()):
        improved = counts.get("improved_count", 0)
        poor = counts.get("worse_count", 0) + counts.get("insufficient_data_count", 0) + counts.get("failed_count", 0)
        records.append(
            {
                "field_family": family,
                "total_count": counts.get("total_count", 0),
                "improved_count": improved,
                "mixed_count": counts.get("mixed_count", 0),
                "worse_count": counts.get("worse_count", 0),
                "insufficient_count": counts.get("insufficient_data_count", 0),
                "failed_count": counts.get("failed_count", 0),
                "recommendation": "reduce_or_review" if poor > 0 and improved == 0 else "observe_only",
            }
        )
    return records


def _generation_policy_recommendations(
    *,
    counts: Dict[str, int],
    improved_ratio: float,
    best_variants: Sequence[Dict[str, Any]],
    invalid_fields: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    only_one_improved = counts["improved_count"] <= 1
    return {
        "settings_variant_experiment_status": "do_not_scale" if improved_ratio < 0.25 or only_one_improved else "review_before_scaling",
        "retain_queue_ids": [str(item.get("queue_id")) for item in best_variants if item.get("queue_id")],
        "retained_variant_action": "observe_or_light_mutation",
        "auto_submission_allowed": False,
        "enable_step12_generation_integration": False,
        "enable_controlled_generation_from_this_experiment": False,
        "scale_settings_variants": False,
        "avoid_invalid_fields": [str(item.get("field")) for item in invalid_fields if item.get("field")],
        "next_recommended_step": "correlation_proxy_or_seed_quality_improvement",
        "reasons": [
            f"improved_count/completed_rows={counts['improved_count']}/{counts['completed_rows']}",
            "only one variant improved" if only_one_improved else "improvement support remains limited",
            "manual settings evidence is insufficient for generation integration",
        ],
    }


def _recommended_action(best_variants: Sequence[Dict[str, Any]]) -> str:
    queue_ids = [str(item.get("queue_id")) for item in best_variants if item.get("queue_id")]
    if queue_ids:
        return f"retain {', '.join(queue_ids)} as observe_or_light_mutation only; do not scale settings variants"
    return "do not retain settings variants; gather better seed quality evidence first"


def _extract_fields(expression: str) -> List[str]:
    fields: List[str] = []
    for token in FIELD_TOKEN_RE.findall(expression):
        lowered = token.lower()
        if lowered in EXPRESSION_OPERATORS:
            continue
        if "_" in lowered or lowered in {"close", "open", "high", "low", "volume", "vwap", "returns"}:
            fields.append(lowered)
    return fields


def _primary_field_family(fields: Sequence[str]) -> str:
    families = [_classify_field_family(field) for field in fields]
    known = [family for family in families if family != "unknown"]
    if not known:
        return "unknown"
    counts = Counter(known)
    max_count = max(counts.values())
    for family, _ in FIELD_FAMILY_RULES:
        if counts.get(family) == max_count:
            return family
    return "unknown"


def _classify_field_family(field_name: str) -> str:
    normalized = str(field_name or "").strip().lower()
    if not normalized:
        return "unknown"
    for family, patterns in FIELD_FAMILY_RULES:
        if any(pattern in normalized for pattern in patterns):
            return family
    return "unknown"


def _classification_from_row(row: Dict[str, Any]) -> str:
    status = str(row.get("variant_status") or "").lower()
    if status == "failed":
        return "insufficient_data"
    if _number(row.get("variant_sharpe")) is None and _number(row.get("variant_fitness")) is None:
        return "insufficient_data"
    baseline_sharpe = _number(row.get("baseline_sharpe"))
    baseline_fitness = _number(row.get("baseline_fitness"))
    variant_sharpe = _number(row.get("variant_sharpe"))
    variant_fitness = _number(row.get("variant_fitness"))
    if baseline_sharpe is None and baseline_fitness is None:
        return "insufficient_data"
    if variant_sharpe is not None and baseline_sharpe is not None and variant_fitness is not None and baseline_fitness is not None:
        if variant_sharpe > baseline_sharpe and variant_fitness > baseline_fitness:
            return "improved"
        if variant_sharpe < baseline_sharpe and variant_fitness < baseline_fitness:
            return "worse"
        return "mixed"
    return "insufficient_data"


def _queue_ids_for_pattern(comparisons: Sequence[Dict[str, Any]], pattern: str, classes: set[str]) -> List[str]:
    queue_ids = []
    for item in comparisons:
        if item.get("classification") not in classes:
            continue
        if _settings_key(_safe_dict(item.get("proposed_settings"))) == pattern and item.get("queue_id"):
            queue_ids.append(str(item["queue_id"]))
    return sorted(queue_ids)


def _settings_key(settings: Dict[str, Any]) -> str:
    if not settings:
        return "unknown_settings"
    return "; ".join(f"{key}={settings.get(key)}" for key in sorted(settings))


def _pattern_markdown_lines(items: Sequence[Dict[str, Any]], detail_key: str) -> List[str]:
    if not items:
        return ["- None."]
    lines = []
    for item in items:
        count = item.get("improved_count")
        if count is None:
            count = item.get("worse_count", 0) + item.get("mixed_count", 0) + item.get("insufficient_count", 0)
        lines.append(f"- {item.get('settings_pattern')}: count={count}, {detail_key}={item.get(detail_key)}")
    return lines


def _variant_markdown_lines(items: Sequence[Dict[str, Any]]) -> List[str]:
    if not items:
        return ["- None."]
    return [
        f"- {item.get('queue_id')}: alpha_id={item.get('alpha_id')}, sharpe={item.get('variant_sharpe')}, fitness={item.get('variant_fitness')}, action={item.get('recommended_action')}"
        for item in items
    ]


def _base_status(path: Path) -> Dict[str, Any]:
    return {
        "path": str(path),
        "status": "unknown",
        "record_count": 0,
        "malformed_lines": 0,
        "skipped_lines": 0,
    }


def _safe_dict(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _safe_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _int(value: Any) -> Optional[int]:
    number = _number(value)
    if number is None:
        return None
    return int(number)


if __name__ == "__main__":
    raise SystemExit(main())
