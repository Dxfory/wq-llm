"""Build a minimal unified research state report from sidecar memory files."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[2]
DEFAULTS = {
    "pattern": ROOT / "generation_two" / "memory" / "pattern_diagnosis_latest.json",
    "elite_pool": ROOT / "generation_two" / "memory" / "elite_seed_pool.jsonl",
    "family_memory": ROOT / "generation_two" / "memory" / "family_memory.jsonl",
    "ab_pairs": ROOT / "generation_two" / "memory" / "ab_pair_plan.jsonl",
    "ab_hybrids": ROOT / "generation_two" / "memory" / "ab_hybrid_candidates.jsonl",
    "feedback": ROOT / "generation_two" / "memory" / "failure_feedback.jsonl",
    "quality": ROOT / "generation_two" / "memory" / "ra_quality_scores.jsonl",
    "settings_plan": ROOT / "generation_two" / "memory" / "settings_evolution_plan.jsonl",
    "sa_report": ROOT / "generation_two" / "reports" / "sa_readiness_report.json",
    "combo_candidates": ROOT / "generation_two" / "memory" / "combo_candidates.jsonl",
    "field_family_audit": ROOT / "generation_two" / "memory" / "field_family_classifier_audit.json",
    "settings_evidence": ROOT / "generation_two" / "memory" / "settings_variant_evidence.json",
    "correlation_proxy": ROOT / "generation_two" / "reports" / "correlation_proxy_report.json",
    "quantml_adapter": ROOT / "generation_two" / "reports" / "quantml_template_adapter_report.json",
    "seed_diversity": ROOT / "generation_two" / "memory" / "seed_diversity_recommendations.jsonl",
    "semantic_validation": ROOT / "generation_two" / "memory" / "semantic_alpha_validation_results.jsonl",
    "new_candidate_pool": ROOT / "generation_two" / "memory" / "new_candidate_pool.jsonl",
    "field_family_label_refresh": ROOT / "generation_two" / "memory" / "field_family_label_refresh.jsonl",
    "headless_results": ROOT / "generation_two" / "memory" / "headless_simulation_results_normalized.jsonl",
    "report_out": ROOT / "generation_two" / "reports" / "research_state_report.json",
    "summary_out": ROOT / "generation_two" / "reports" / "research_state_summary.md",
}

JSON_INPUTS = {"pattern", "sa_report", "field_family_audit", "settings_evidence", "correlation_proxy", "quantml_adapter"}
JSONL_INPUTS = {
    "elite_pool",
    "family_memory",
    "ab_pairs",
    "ab_hybrids",
    "feedback",
    "quality",
    "settings_plan",
    "combo_candidates",
    "seed_diversity",
    "semantic_validation",
    "new_candidate_pool",
    "field_family_label_refresh",
    "headless_results",
}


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


def build_research_state_report(
    *,
    paths: Dict[str, str | Path],
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    input_status: Dict[str, Dict[str, Any]] = {}
    json_payloads: Dict[str, Any] = {}
    jsonl_records: Dict[str, List[Dict[str, Any]]] = {}
    for name in sorted(JSON_INPUTS):
        payload, status = safe_read_json(paths[name])
        if name == "quantml_adapter" and status.get("status") == "missing":
            status = {**status, "status": "optional_missing", "optional": True}
        json_payloads[name] = payload
        input_status[name] = status
    for name in sorted(JSONL_INPUTS):
        records, status = safe_read_jsonl(paths[name])
        jsonl_records[name] = records
        input_status[name] = status

    summaries = {
        "pattern_diagnosis_summary": summarize_pattern_diagnosis(json_payloads.get("pattern")),
        "elite_seed_summary": summarize_elite_seed_pool(jsonl_records.get("elite_pool", [])),
        "family_memory_summary": summarize_family_memory(jsonl_records.get("family_memory", [])),
        "ab_pair_summary": summarize_ab_pairs(jsonl_records.get("ab_pairs", [])),
        "ab_hybrid_summary": summarize_ab_hybrids(jsonl_records.get("ab_hybrids", [])),
        "failure_feedback_summary": summarize_failure_feedback(jsonl_records.get("feedback", [])),
        "ra_quality_summary": summarize_ra_quality(jsonl_records.get("quality", [])),
        "settings_evolution_summary": summarize_settings_evolution(jsonl_records.get("settings_plan", [])),
        "sa_readiness_summary": summarize_sa_readiness(json_payloads.get("sa_report")),
        "combo_candidate_summary": summarize_combo_candidates(jsonl_records.get("combo_candidates", [])),
        "field_family_audit_summary": summarize_field_family_audit(
            json_payloads.get("field_family_audit"),
            input_status.get("field_family_audit", {}),
        ),
        "settings_variant_evidence_summary": summarize_settings_variant_evidence(
            json_payloads.get("settings_evidence"),
            input_status.get("settings_evidence", {}),
        ),
        "correlation_proxy_summary": summarize_correlation_proxy(
            json_payloads.get("correlation_proxy"),
            input_status.get("correlation_proxy", {}),
        ),
        "quantml_adapter_summary": summarize_quantml_adapter(
            json_payloads.get("quantml_adapter"),
            input_status.get("quantml_adapter", {}),
        ),
        "seed_diversity_recommendation_summary": summarize_seed_diversity_recommendations(
            jsonl_records.get("seed_diversity", []),
            input_status.get("seed_diversity", {}),
        ),
        "phase1_sidecar_summary": summarize_phase1_sidecars(jsonl_records, input_status),
    }
    recommendations = build_recommendations(summaries=summaries, input_status=input_status)
    input_file_counts = summarize_input_file_counts(input_status)
    key_summary_metrics = summarize_key_metrics(summaries)
    return {
        "generated_at": generated_at(seed),
        "input_file_status": input_status,
        "input_files_read": summarize_input_files_read(input_status),
        "input_file_counts": input_file_counts,
        "key_summary_metrics": key_summary_metrics,
        **summaries,
        **recommendations,
    }


def render_markdown_summary(report: Dict[str, Any]) -> str:
    blocking = report.get("blocking_issues") or []
    hints = report.get("generation_policy_hints") or {}
    overall = "Blocked" if blocking else ("Delay integration" if hints.get("delay_generation_integration") else "Ready for next sidecar policy step")
    lines = [
        "# Research State Summary",
        "",
        "## Overall status",
        "",
        f"- {overall}",
        "",
        "## Input file status",
        "",
    ]
    for name, status in sorted((report.get("input_file_status") or {}).items()):
        detail = f"{status.get('status', 'unknown')}"
        if status.get("record_count") is not None:
            detail += f", records={status['record_count']}"
        if status.get("malformed_lines"):
            detail += f", malformed={status['malformed_lines']}"
        if status.get("skipped_lines"):
            detail += f", skipped={status['skipped_lines']}"
        lines.append(f"- {name}: {detail}")

    lines.extend(["", "## Input file counts", ""])
    counts = report.get("input_file_counts") or {}
    for key in [
        "total_inputs",
        "read_inputs",
        "missing_inputs",
        "empty_inputs",
        "malformed_inputs",
        "malformed_lines",
        "skipped_lines",
    ]:
        lines.append(f"- {key}: {counts.get(key, 0)}")

    lines.extend(["", "## Key sidecar metrics", ""])
    metrics = report.get("key_summary_metrics") or {}
    feedback = report.get("failure_feedback_summary") or {}
    settings = report.get("settings_evolution_summary") or {}
    quality = report.get("ra_quality_summary") or {}
    sa = report.get("sa_readiness_summary") or {}
    for key in [
        "elite_seed_count",
        "family_count",
        "ab_pair_count",
        "ab_hybrid_candidate_count",
        "feedback_count",
        "ra_quality_count",
        "settings_plan_count",
        "combo_candidate_count",
        "field_family_old_unknown_count",
        "field_family_reclassified_count",
        "field_family_remaining_unknown_count",
        "sa_readiness_status",
    ]:
        lines.append(f"- {key}: {metrics.get(key, 0) if key != 'sa_readiness_status' else metrics.get(key) or 'unknown'}")
    audit = report.get("field_family_audit_summary") or {}
    lines.extend(["", "## Field Family Audit", ""])
    lines.append(f"- audit_status: {audit.get('audit_status') or 'unknown'}")
    lines.append(f"- old_unknown_count: {audit.get('old_unknown_count', 0)}")
    lines.append(f"- reclassified_count: {audit.get('reclassified_count', 0)}")
    lines.append(f"- remaining_unknown_count: {audit.get('remaining_unknown_count', 0)}")
    improved = "yes" if audit.get("unknown_family_risk_improved") else "no"
    lines.append(f"- unknown_family_risk_improved: {improved}")
    if audit.get("step11_should_rerun"):
        lines.append("- step11_should_rerun: yes")
    else:
        lines.append("- step11_should_rerun: no")
    if audit.get("remaining_unknown_count"):
        lines.append("- warning: remaining unknown families should be reviewed, but are not a hard blocker by themselves.")
    settings_evidence = report.get("settings_variant_evidence_summary") or {}
    lines.extend(["", "## Settings Variant Evidence", ""])
    lines.append(f"- evidence_status: {settings_evidence.get('evidence_status') or 'unknown'}")
    lines.append(f"- verdict: {settings_evidence.get('overall_verdict') or 'unknown'}")
    lines.append(f"- experiment_status: {settings_evidence.get('experiment_status') or 'unknown'}")
    improved_ratio = settings_evidence.get("improved_ratio")
    lines.append(f"- improved_ratio: {improved_ratio if improved_ratio is not None else 'unknown'}")
    lines.append(f"- completed_rows: {settings_evidence.get('completed_rows', 0)}")
    lines.append(f"- improved_count: {settings_evidence.get('improved_count', 0)}")
    lines.extend(["", "### Settings Variant Keep Patterns", ""])
    lines.extend(_markdown_settings_pattern_bullets(settings_evidence.get("keep_patterns")))
    lines.extend(["", "### Settings Variant Invalid Fields", ""])
    invalid_fields = _invalid_field_names(settings_evidence)
    if invalid_fields:
        lines.extend(f"- {field}" for field in invalid_fields)
    else:
        lines.append("- None.")
    next_action = _safe_mapping(settings_evidence.get("generation_policy_recommendations")).get("next_recommended_step")
    lines.append(f"- recommended_next_action: {next_action or 'correlation_proxy_or_seed_quality_improvement'}")
    correlation = report.get("correlation_proxy_summary") or {}
    seed_diversity = report.get("seed_diversity_recommendation_summary") or {}
    lines.extend(["", "## Correlation Proxy", ""])
    lines.append(f"- proxy_status: {correlation.get('proxy_status') or 'unknown'}")
    lines.append(f"- total_seeds_analyzed: {correlation.get('total_seeds_analyzed', 0)}")
    lines.append(f"- duplicate_count: {correlation.get('duplicate_count', 0)}")
    lines.append(f"- near_duplicate_count: {correlation.get('near_duplicate_count', 0)}")
    lines.append(f"- diversity_verdict: {correlation.get('diversity_verdict') or 'unknown'}")
    lines.append(f"- recommended_next_action: {correlation.get('recommended_next_action') or 'unknown'}")
    if (seed_diversity.get("keep_core_seed_count") or 0) == 0:
        lines.append("- step12_recommendation: not_recommended; zero keep_core_seed recommendations.")
    if correlation.get("diversity_verdict") == "diverse_enough_for_analysis":
        lines.append("- note: structural duplication is not the primary blocker.")
    lines.extend(["", "### Correlation Proxy Invalid Fields", ""])
    correlation_invalid_fields = _string_list(correlation.get("invalid_fields"))
    if correlation_invalid_fields:
        lines.extend(f"- {field}" for field in correlation_invalid_fields)
    else:
        lines.append("- None.")
    lines.extend(["", "## Seed Diversity Recommendations", ""])
    lines.append(f"- recommendation_status: {seed_diversity.get('recommendation_status') or 'unknown'}")
    lines.append(f"- total_recommendations: {seed_diversity.get('total_recommendations', 0)}")
    lines.append(f"- keep_core_seed_count: {seed_diversity.get('keep_core_seed_count', 0)}")
    lines.append(f"- mutate_light_count: {seed_diversity.get('mutate_light_count', 0)}")
    lines.append(f"- observe_only_count: {seed_diversity.get('observe_only_count', 0)}")
    lines.append(f"- avoid_settings_scale_count: {seed_diversity.get('avoid_settings_scale_count', 0)}")
    lines.append(f"- reject_invalid_field_count: {seed_diversity.get('reject_invalid_field_count', 0)}")
    lines.append(f"- reject_weak_count: {seed_diversity.get('reject_weak_count', 0)}")
    lines.append("- recommended_next_action: Seed Quality Improvement Planner")
    lines.extend(["", "### Seed Diversity Action Distribution", ""])
    lines.extend(_markdown_counter(seed_diversity.get("action_distribution")))
    lines.extend(["", "### Mutate Light Candidates", ""])
    lines.extend(_markdown_seed_candidate_bullets(seed_diversity.get("top_mutate_light_candidates")))
    lines.extend(["", "### Avoid Settings Scale Candidates", ""])
    lines.extend(_markdown_seed_candidate_bullets(seed_diversity.get("avoid_settings_scale_candidates")))
    lines.extend(["", "### Seed Diversity Invalid Fields", ""])
    seed_invalid_fields = _string_list(seed_diversity.get("invalid_fields"))
    if seed_invalid_fields:
        lines.extend(f"- {field}" for field in seed_invalid_fields)
    else:
        lines.append("- None.")
    phase1 = report.get("phase1_sidecar_summary") or {}
    semantic = phase1.get("semantic_validation") or {}
    candidate_pool = phase1.get("new_candidate_pool") or {}
    label_refresh = phase1.get("field_family_label_refresh") or {}
    headless = phase1.get("headless_import") or {}
    lines.extend(["", "## Phase 1 Sidecar Evidence", ""])
    lines.append(f"- evidence_status: {phase1.get('evidence_status') or 'unknown'}")
    lines.append(f"- ready_for_generation_integration: {'yes' if phase1.get('ready_for_generation_integration') else 'no'}")
    lines.append(f"- semantic_total: {semantic.get('total_candidates', 0)}")
    lines.append(f"- semantic_pass: {semantic.get('pass_count', 0)}")
    lines.append(f"- semantic_review: {semantic.get('review_count', 0)}")
    lines.append(f"- semantic_blocked: {semantic.get('blocked_count', 0)}")
    lines.append(f"- new_candidate_count: {candidate_pool.get('candidate_count', 0)}")
    lines.append(f"- new_candidate_auto_flags: {candidate_pool.get('unsafe_auto_flag_count', 0)}")
    lines.append(f"- field_refresh_changed: {label_refresh.get('changed_count', 0)}")
    lines.append(f"- field_refresh_unknown_fields: {label_refresh.get('unknown_field_count', 0)}")
    lines.append(f"- headless_total: {headless.get('total_results', 0)}")
    lines.append(f"- headless_successful: {headless.get('successful_count', 0)}")
    lines.append(f"- headless_rejected: {headless.get('rejected_count', 0)}")
    lines.append(f"- headless_timeout: {headless.get('timeout_count', 0)}")
    lines.append(f"- headless_unknown: {headless.get('unknown_count', 0)}")
    lines.extend(["", "### Phase 1 Blocking Reasons", ""])
    lines.extend(_markdown_bullets(phase1.get("blocking_reasons") or ["No Phase 1 sidecar blocker recorded."]))
    quantml = report.get("quantml_adapter_summary") or {}
    lines.extend(["", "## QuantML Template Adapter", ""])
    lines.append(f"- adapter_status: {quantml.get('adapter_status') or 'unknown'}")
    lines.append(f"- prototype_count: {quantml.get('prototype_count', 0)}")
    lines.append(f"- external_field_count: {quantml.get('external_field_count', 0)}")
    lines.append(f"- adapted_candidate_count: {quantml.get('adapted_candidate_count', 0)}")
    lines.append(f"- high_priority_candidate_count: {quantml.get('high_priority_candidate_count', 0)}")
    lines.append(f"- sidecar_only: {'yes' if quantml.get('sidecar_only') else 'no'}")
    lines.append(f"- recommended_next_action: {quantml.get('recommended_next_action') or 'build_quantml_template_adapter'}")
    lines.extend(["", "### QuantML Slot Candidate Distribution", ""])
    lines.extend(_markdown_counter(quantml.get("slot_candidate_distribution")))
    lines.extend(["", "### QuantML Top Candidates", ""])
    lines.extend(_markdown_quantml_candidate_bullets(quantml.get("top_candidates")))
    lines.extend(["", "## What is working", ""])
    lines.extend(_markdown_bullets(_what_is_working(report)))
    lines.extend(["", "## What is weak", ""])
    lines.extend(_markdown_bullets(_what_is_weak(report)))
    lines.extend(["", "## Top recommended operators / patterns", ""])
    lines.extend(_markdown_recommendation_bullets(report.get("operator_recommendations", {}).get("increase")))
    lines.extend(["", "## Operators / patterns to reduce", ""])
    lines.extend(_markdown_recommendation_bullets(report.get("operator_recommendations", {}).get("reduce")))
    lines.extend(["", "## Field families to increase / reduce", ""])
    lines.extend(_markdown_recommendation_bullets(report.get("field_family_recommendations", {}).get("increase"), prefix="Increase"))
    lines.extend(_markdown_recommendation_bullets(report.get("field_family_recommendations", {}).get("reduce"), prefix="Reduce"))
    lines.extend(["", "## Failure label distribution", ""])
    lines.extend(_markdown_counter(feedback.get("label_distribution")))
    lines.extend(["", "## Quality action distribution", ""])
    lines.extend(_markdown_counter(quality.get("action_distribution")))
    lines.extend(["", "## Settings plan priority distribution", ""])
    lines.extend(_markdown_counter(settings.get("priority_distribution")))
    lines.extend(["", "## SA readiness status", ""])
    lines.append(f"- {sa.get('readiness_status') or 'unknown'}")
    for issue in sa.get("blocking_issues") or []:
        lines.append(f"- Blocking: {issue}")
    lines.extend(["", "## Immediate next steps", ""])
    for action in report.get("next_actions") or ["No immediate action generated."]:
        lines.append(f"- {action}")
    lines.extend(["", "## Immediate next recommended steps", ""])
    for action in report.get("next_actions") or ["No immediate action generated."]:
        lines.append(f"- {action}")
    lines.extend(["", "## Do not-do warnings", ""])
    lines.extend(_markdown_bullets(_do_not_do_warnings(report)))
    lines.append("")
    return "\n".join(lines)


def summarize_pattern_diagnosis(payload: Any) -> Dict[str, Any]:
    if not isinstance(payload, dict):
        return {
            "positive_ratio": None,
            "avg_sharpe": None,
            "best_sharpe": None,
            "worst_sharpe": None,
            "operator_stats": {},
            "field_family_stats": {},
            "lookback_stats": {},
            "recommendations": [],
        }
    total = _first_number(payload, ["total_rows", "total_count", "rows"])
    positive = _first_number(payload, ["positive_count", "positive_rows"])
    positive_ratio = _safe_float(payload.get("positive_ratio"))
    if positive_ratio is None and total and positive is not None:
        positive_ratio = round(positive / total, 6) if total else None
    return {
        "positive_ratio": positive_ratio,
        "avg_sharpe": _first_number(payload, ["avg_sharpe", "average_sharpe"]),
        "best_sharpe": _first_number(payload, ["best_sharpe", "max_sharpe"]),
        "worst_sharpe": _first_number(payload, ["worst_sharpe", "min_sharpe"]),
        "operator_stats": _safe_mapping(payload.get("operator_stats") or payload.get("operator_performance")),
        "field_family_stats": _safe_mapping(payload.get("field_family_stats") or payload.get("field_family_performance")),
        "lookback_stats": _safe_mapping(payload.get("lookback_stats") or payload.get("lookback_performance")),
        "recommendations": _safe_list(payload.get("recommendations")),
    }


def summarize_elite_seed_pool(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    sharpes = [_safe_float(record.get("sharpe")) for record in records]
    sharpes = [value for value in sharpes if value is not None]
    return {
        "seed_count": len(records),
        "average_sharpe": _average(sharpes),
        "best_sharpe": max(sharpes) if sharpes else None,
        "primary_field_family_distribution": _counter(record.get("primary_field_family") for record in records),
        "structure_family_diversity": len({str(record.get("structure_family_key")) for record in records if record.get("structure_family_key")}),
        "top_seeds_by_sharpe": _top_records(records, "sharpe"),
        "top_seeds_by_quality_score": _top_records(records, "quality_score"),
    }


def summarize_family_memory(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    sortable = [record for record in records if _safe_float(record.get("best_sharpe") or record.get("avg_sharpe")) is not None]
    best = sorted(
        sortable,
        key=lambda item: (-(_safe_float(item.get("best_sharpe")) or _safe_float(item.get("avg_sharpe")) or 0.0), _family_key(item)),
    )[:10]
    weak = sorted(
        sortable,
        key=lambda item: (_safe_float(item.get("avg_sharpe")) or _safe_float(item.get("best_sharpe")) or 0.0, _family_key(item)),
    )[:10]
    repeated_bad = [
        _family_record(record)
        for record in sorted(records, key=_family_key)
        if (_safe_float(record.get("count")) or 0) > 1 and (_safe_float(record.get("avg_sharpe")) or 0) < 0
    ]
    return {
        "family_count": len(records),
        "best_families": [_family_record(record) for record in best],
        "weak_families": [_family_record(record) for record in weak],
        "repeated_bad_families": repeated_bad[:10],
    }


def summarize_ab_pairs(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    parent_ids: List[str] = []
    for record in records:
        for key in ("a_seed_id", "b_seed_id", "a_alpha_id", "b_alpha_id", "a_source_row_id", "b_source_row_id"):
            if record.get(key) is not None:
                parent_ids.append(str(record[key]))
    usage = {key: value for key, value in _counter(parent_ids).items() if value > 1}
    return {
        "pair_count": len(records),
        "tag_pair_distribution": _counter(record.get("tag_pair") for record in records),
        "purpose_distribution": _counter(record.get("purpose") for record in records),
        "repeated_parent_usage": usage,
    }


def summarize_ab_hybrids(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    resolved_count = sum(1 for record in records if record.get("resolved_expression") not in (None, ""))
    mostly_resolved = bool(records) and resolved_count > len(records) / 2
    return {
        "hybrid_candidate_count": len(records),
        "mode_distribution": _counter(record.get("mode") for record in records),
        "safety_status_distribution": _counter(record.get("safety_status") for record in records),
        "resolved_expression_not_null_count": resolved_count,
        "resolved_expression_warning": "resolved_expression is mostly populated" if mostly_resolved else None,
    }


def summarize_failure_feedback(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    severe = {"malformed_expression", "unknown_operator", "submit_failed", "runtime_timeout"}
    labels = [str(record.get("failure_label")) for record in records if record.get("failure_label")]
    return {
        "feedback_count": len(records),
        "label_distribution": _counter(labels),
        "severe_labels_count": sum(1 for label in labels if label in severe),
        "top_recommended_fixes": _top_counter(record.get("recommended_fix") for record in records),
    }


def summarize_ra_quality(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    actions = _counter(record.get("action") for record in records)
    quality_scores = [_safe_float(record.get("quality_score")) for record in records]
    risk_scores = [_safe_float(record.get("risk_score")) for record in records]
    return {
        "total_scored": len(records),
        "action_distribution": actions,
        "average_quality_score": _average([value for value in quality_scores if value is not None]),
        "average_risk_score": _average([value for value in risk_scores if value is not None]),
        "elite_seed_candidate_count": actions.get("elite_seed_candidate", 0),
        "mutate_light_count": actions.get("mutate_light", 0),
        "mutate_heavy_count": actions.get("mutate_heavy", 0),
        "reject_count": actions.get("reject", 0),
        "inverse_candidate_count": sum(1 for record in records if bool(record.get("inverse_candidate"))),
    }


def summarize_settings_evolution(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    feedback_reasons: List[str] = []
    neutralizations: List[Any] = []
    decays: List[Any] = []
    truncations: List[Any] = []
    for record in records:
        labels = [str(label) for label in _safe_list(record.get("feedback_labels")) if label]
        feedback_reasons.extend(labels)
        if not labels and record.get("reason"):
            feedback_reasons.append(str(record["reason"]))
        settings = record.get("proposed_settings")
        if isinstance(settings, dict):
            neutralizations.append(settings.get("neutralization"))
            decays.append(settings.get("decay"))
            truncations.append(settings.get("truncation"))
    return {
        "settings_plan_count": len(records),
        "priority_distribution": _counter(record.get("priority") for record in records),
        "top_feedback_reasons": _top_counter(feedback_reasons),
        "common_proposed_neutralization": _counter(neutralizations),
        "common_proposed_decay": _counter(decays),
        "common_proposed_truncation": _counter(truncations),
    }


def summarize_sa_readiness(payload: Any) -> Dict[str, Any]:
    if not isinstance(payload, dict):
        return {
            "readiness_status": None,
            "selected_combo_candidates": 0,
            "blocking_issues": [],
            "recommended_next_actions": [],
            "distinct_field_families": 0,
            "distinct_structure_families": 0,
        }
    return {
        "readiness_status": payload.get("readiness_status"),
        "selected_combo_candidates": _first_number(payload, ["selected_combo_candidates"]) or 0,
        "blocking_issues": _safe_list(payload.get("blocking_issues")),
        "recommended_next_actions": _safe_list(payload.get("recommended_next_actions")),
        "distinct_field_families": _first_number(payload, ["distinct_field_families"]) or 0,
        "distinct_structure_families": _first_number(payload, ["distinct_structure_families"]) or 0,
    }


def summarize_combo_candidates(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    quality_scores = [_safe_float(record.get("quality_score")) for record in records]
    risk_scores = [_safe_float(record.get("risk_score")) for record in records]
    return {
        "combo_candidate_count": len(records),
        "average_quality_score": _average([value for value in quality_scores if value is not None]),
        "average_risk_score": _average([value for value in risk_scores if value is not None]),
        "field_family_distribution": _counter(record.get("primary_field_family") for record in records),
        "action_source_distribution": _counter(record.get("action_source") for record in records),
    }


def summarize_field_family_audit(payload: Any, status: Dict[str, Any]) -> Dict[str, Any]:
    if status.get("status") != "ok" or not isinstance(payload, dict):
        return {
            "audit_status": status.get("status") or "missing",
            "old_unknown_count": 0,
            "reclassified_count": 0,
            "remaining_unknown_count": 0,
            "total_records_scanned": 0,
            "family_distribution_before": {},
            "family_distribution_after": {},
            "unknown_examples": [],
            "unknown_family_risk_improved": False,
            "remaining_unknown_warning": None,
            "step11_should_rerun": False,
        }
    counts = _safe_mapping(payload.get("counts"))
    old_unknown = int(_safe_float(counts.get("records_with_old_unknown_family")) or 0)
    reclassified = int(_safe_float(counts.get("records_reclassified_from_unknown_to_known")) or 0)
    remaining = int(_safe_float(counts.get("remaining_unknown")) or 0)
    total_records = int(_safe_float(counts.get("total_records_scanned")) or 0)
    improved = bool(old_unknown and remaining <= old_unknown * 0.10)
    candidate_summary = _safe_mapping(payload.get("candidate_field_summary"))
    unknown_examples = _safe_list(candidate_summary.get("unknown_field_examples"))
    if not unknown_examples:
        for item in _safe_list(payload.get("remaining_unknown_examples")):
            if isinstance(item, dict):
                unknown_examples.extend(_safe_list(item.get("fields")))
    unknown_examples = _dedupe_sorted([str(item) for item in unknown_examples if item])[:20]
    return {
        "audit_status": "ok",
        "old_unknown_count": old_unknown,
        "reclassified_count": reclassified,
        "remaining_unknown_count": remaining,
        "total_records_scanned": total_records,
        "family_distribution_before": _safe_mapping(payload.get("family_distribution_before")),
        "family_distribution_after": _safe_mapping(payload.get("family_distribution_after")),
        "unknown_examples": unknown_examples,
        "unknown_family_risk_improved": improved,
        "remaining_unknown_warning": "remaining unknown families require review but are not a hard blocker by themselves" if remaining > 0 else None,
        "step11_should_rerun": reclassified > 0,
    }


def summarize_settings_variant_evidence(payload: Any, status: Dict[str, Any]) -> Dict[str, Any]:
    if status.get("status") != "ok" or not isinstance(payload, dict):
        return {
            "evidence_status": status.get("status") or "missing",
            "experiment_status": None,
            "overall_verdict": None,
            "improved_ratio": None,
            "completed_rows": 0,
            "improved_count": 0,
            "keep_patterns": [],
            "reject_patterns": [],
            "invalid_fields": [],
            "best_variants": [],
            "generation_policy_recommendations": {},
        }
    counts = _safe_mapping(payload.get("counts"))
    generation_recs = _safe_mapping(payload.get("generation_policy_recommendations"))
    return {
        "evidence_status": "ok",
        "experiment_status": payload.get("experiment_status"),
        "overall_verdict": payload.get("overall_verdict"),
        "improved_ratio": _safe_float(payload.get("improved_ratio_completed") or payload.get("improved_ratio")),
        "completed_rows": int(_safe_float(counts.get("completed_rows")) or 0),
        "improved_count": int(_safe_float(counts.get("improved_count")) or 0),
        "keep_patterns": _compact_settings_patterns(payload.get("keep_patterns") or payload.get("helpful_settings_patterns")),
        "reject_patterns": _compact_settings_patterns(payload.get("reject_patterns") or payload.get("harmful_settings_patterns")),
        "invalid_fields": _compact_invalid_fields(payload.get("invalid_fields")),
        "best_variants": _compact_settings_variants(payload.get("best_variants")),
        "generation_policy_recommendations": {
            "settings_variant_experiment_status": generation_recs.get("settings_variant_experiment_status"),
            "retain_queue_ids": _string_list(generation_recs.get("retain_queue_ids")),
            "retained_variant_action": generation_recs.get("retained_variant_action"),
            "auto_submission_allowed": bool(generation_recs.get("auto_submission_allowed")),
            "enable_step12_generation_integration": bool(generation_recs.get("enable_step12_generation_integration")),
            "enable_controlled_generation_from_this_experiment": bool(
                generation_recs.get("enable_controlled_generation_from_this_experiment")
            ),
            "scale_settings_variants": bool(generation_recs.get("scale_settings_variants")),
            "avoid_invalid_fields": _string_list(generation_recs.get("avoid_invalid_fields")),
            "next_recommended_step": generation_recs.get("next_recommended_step"),
            "reasons": _string_list(generation_recs.get("reasons")),
        },
    }


def summarize_correlation_proxy(payload: Any, status: Dict[str, Any]) -> Dict[str, Any]:
    if status.get("status") != "ok" or not isinstance(payload, dict):
        return {
            "proxy_status": status.get("status") or "missing",
            "total_seeds_analyzed": 0,
            "duplicate_count": 0,
            "near_duplicate_count": 0,
            "diversity_verdict": None,
            "recommended_next_action": None,
            "invalid_fields": [],
            "risk_warnings": [],
        }
    diversity_verdict = payload.get("diversity_verdict")
    if not diversity_verdict:
        diversity_verdict = "diverse_enough_for_analysis" if payload.get("diversity_sufficient") else "seed_pool_needs_diversity_improvement"
    return {
        "proxy_status": "ok",
        "total_seeds_analyzed": int(_safe_float(payload.get("total_seeds_analyzed")) or 0),
        "duplicate_count": int(_safe_float(payload.get("duplicate_count")) or 0),
        "near_duplicate_count": int(_safe_float(payload.get("near_duplicate_count")) or 0),
        "diversity_verdict": diversity_verdict,
        "recommended_next_action": payload.get("recommended_next_action"),
        "invalid_fields": _string_list(payload.get("invalid_fields_found") or payload.get("invalid_fields")),
        "risk_warnings": _string_list(payload.get("risk_warnings")),
    }


def summarize_seed_diversity_recommendations(
    records: Sequence[Dict[str, Any]],
    status: Dict[str, Any],
) -> Dict[str, Any]:
    if status.get("status") not in {"ok", "empty"}:
        return {
            "recommendation_status": status.get("status") or "missing",
            "total_recommendations": 0,
            "action_distribution": {},
            "keep_core_seed_count": 0,
            "mutate_light_count": 0,
            "observe_only_count": 0,
            "avoid_settings_scale_count": 0,
            "reject_invalid_field_count": 0,
            "reject_weak_count": 0,
            "top_mutate_light_candidates": [],
            "avoid_settings_scale_candidates": [],
            "rejected_candidates": [],
            "invalid_fields": [],
        }
    action_distribution = _counter(record.get("recommendation") for record in records)
    invalid_fields = _dedupe_sorted(
        field
        for record in records
        for field in _string_list(record.get("invalid_fields"))
    )
    mutate_light = _top_seed_recommendations(
        [record for record in records if record.get("recommendation") == "mutate_light"]
    )
    avoid_settings_scale = _top_seed_recommendations(
        [record for record in records if record.get("recommendation") == "avoid_settings_scale"]
    )
    rejected = _top_seed_recommendations(
        [
            record
            for record in records
            if str(record.get("recommendation") or "").startswith("reject")
        ]
    )
    return {
        "recommendation_status": "ok" if status.get("status") == "ok" else "empty",
        "total_recommendations": len(records),
        "action_distribution": action_distribution,
        "keep_core_seed_count": action_distribution.get("keep_core_seed", 0),
        "mutate_light_count": action_distribution.get("mutate_light", 0),
        "observe_only_count": action_distribution.get("observe_only", 0),
        "avoid_settings_scale_count": action_distribution.get("avoid_settings_scale", 0),
        "reject_invalid_field_count": action_distribution.get("reject_invalid_field", 0),
        "reject_weak_count": action_distribution.get("reject_weak", 0),
        "top_mutate_light_candidates": mutate_light,
        "avoid_settings_scale_candidates": avoid_settings_scale,
        "rejected_candidates": rejected,
        "invalid_fields": invalid_fields,
    }


def summarize_quantml_adapter(payload: Any, status: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(payload, dict):
        adapter_status = "missing" if status.get("status") in {"missing", "optional_missing"} else "empty"
        return {
            "adapter_status": adapter_status,
            "prototype_count": 0,
            "external_field_count": 0,
            "field_mapping_candidate_count": 0,
            "adapted_candidate_count": 0,
            "high_priority_candidate_count": 0,
            "sidecar_only": True,
            "slot_candidate_distribution": {},
            "candidate_template_distribution": {},
            "top_candidates": [],
            "recommended_next_action": "build_quantml_template_adapter",
        }
    return {
        "adapter_status": status.get("status") or "unknown",
        "adapter_version": payload.get("adapter_version"),
        "source_project": payload.get("source_project"),
        "prototype_count": int(_safe_float(payload.get("prototype_count")) or 0),
        "external_field_count": int(_safe_float(payload.get("external_field_count")) or 0),
        "field_mapping_candidate_count": int(_safe_float(payload.get("field_mapping_candidate_count")) or 0),
        "adapted_candidate_count": int(_safe_float(payload.get("adapted_candidate_count")) or 0),
        "high_priority_candidate_count": int(_safe_float(payload.get("high_priority_candidate_count")) or 0),
        "sidecar_only": bool(payload.get("sidecar_only")),
        "auto_submit_allowed": bool(payload.get("auto_submit_allowed")),
        "auto_simulate_allowed": bool(payload.get("auto_simulate_allowed")),
        "slot_candidate_distribution": _safe_mapping(payload.get("slot_candidate_distribution")),
        "candidate_template_distribution": _safe_mapping(payload.get("candidate_template_distribution")),
        "missing_slot_distribution": _safe_mapping(payload.get("missing_slot_distribution")),
        "top_candidates": _safe_list(payload.get("top_candidates"))[:10],
        "recommended_next_action": payload.get("next_step") or "manual_or_controlled_small_batch",
        "risk_warnings": _string_list(payload.get("risk_warnings")),
    }


def summarize_phase1_sidecars(
    records: Dict[str, List[Dict[str, Any]]],
    input_status: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    semantic_records = records.get("semantic_validation", [])
    candidate_records = records.get("new_candidate_pool", [])
    refresh_records = records.get("field_family_label_refresh", [])
    headless_records = records.get("headless_results", [])

    semantic_statuses = _counter(record.get("status") for record in semantic_records)
    semantic = {
        "input_status": input_status.get("semantic_validation", {}).get("status") or "missing",
        "total_candidates": len(semantic_records),
        "pass_count": semantic_statuses.get("pass", 0),
        "review_count": semantic_statuses.get("review", 0),
        "blocked_count": semantic_statuses.get("blocked", 0),
        "status_distribution": semantic_statuses,
        "top_block_reasons": _top_counter(
            reason
            for record in semantic_records
            if record.get("status") == "blocked"
            for reason in _string_list(record.get("reasons"))
        ),
        "top_review_warnings": _top_counter(
            warning
            for record in semantic_records
            if record.get("status") == "review"
            for warning in _string_list(record.get("warnings"))
        ),
        "unsafe_auto_flag_count": _unsafe_auto_flag_count(semantic_records),
    }

    candidate_pool = {
        "input_status": input_status.get("new_candidate_pool", {}).get("status") or "missing",
        "candidate_count": len(candidate_records),
        "field_family_distribution": _counter(record.get("field_family") for record in candidate_records),
        "variant_type_distribution": _counter(record.get("variant_type") for record in candidate_records),
        "semantic_status_distribution": _counter(record.get("semantic_status") for record in candidate_records),
        "candidate_pool_status_distribution": _counter(record.get("candidate_pool_status") for record in candidate_records),
        "simulation_mode_distribution": _counter(record.get("simulation_mode") for record in candidate_records),
        "manual_review_required_count": sum(1 for record in candidate_records if bool(record.get("manual_review_required"))),
        "unsafe_auto_flag_count": _unsafe_auto_flag_count(candidate_records),
    }

    unknown_fields = _dedupe_sorted(
        field
        for record in refresh_records
        for field in _string_list(record.get("unknown_fields"))
    )
    label_refresh = {
        "input_status": input_status.get("field_family_label_refresh", {}).get("status") or "missing",
        "record_count": len(refresh_records),
        "changed_count": sum(1 for record in refresh_records if bool(record.get("field_family_changed"))),
        "review_count": sum(1 for record in refresh_records if _safe_list(record.get("review_reasons"))),
        "unknown_field_count": len(unknown_fields),
        "unknown_fields": unknown_fields,
        "canonical_field_family_distribution": _counter(record.get("canonical_field_family") for record in refresh_records),
        "unsafe_auto_flag_count": _unsafe_auto_flag_count(refresh_records),
    }

    normalized_statuses = _counter(record.get("normalized_status") for record in headless_records)
    simulation_statuses = _counter(record.get("simulation_status") for record in headless_records)
    success_statuses = {"success", "successful", "warning_only", "pending_correlation"}
    rejected_statuses = {
        "rejected",
        "failed",
        "fastexpr_error",
        "syntax_error",
        "is_period_mismatch",
        "metric_fail",
        "critical_check_fail",
        "api_error",
        "unknown",
    }
    headless = {
        "input_status": input_status.get("headless_results", {}).get("status") or "missing",
        "total_results": len(headless_records),
        "successful_count": sum(normalized_statuses.get(status, 0) for status in success_statuses),
        "rejected_count": sum(normalized_statuses.get(status, 0) for status in rejected_statuses),
        "timeout_count": normalized_statuses.get("timeout", 0),
        "unknown_count": normalized_statuses.get("unknown", 0),
        "normalized_status_distribution": normalized_statuses,
        "simulation_status_distribution": simulation_statuses,
        "field_family_distribution": _counter(_field_family_from_headless_record(record) for record in headless_records),
    }

    blocking_reasons: List[str] = []
    if semantic["blocked_count"]:
        blocking_reasons.append(f"semantic validator blocked {semantic['blocked_count']} candidate(s)")
    if semantic["review_count"] > semantic["pass_count"]:
        blocking_reasons.append("semantic validation has more review candidates than pass candidates")
    if candidate_pool["candidate_count"] < 10:
        blocking_reasons.append("new candidate pool is below the first controlled-integration minimum of 10")
    if candidate_pool["unsafe_auto_flag_count"] or semantic["unsafe_auto_flag_count"] or label_refresh["unsafe_auto_flag_count"]:
        blocking_reasons.append("one or more Phase 1 sidecar records has unsafe auto submission/simulation flags")
    if label_refresh["unknown_field_count"]:
        blocking_reasons.append("field family label refresh still has unknown fields")
    if headless["total_results"] and not headless["successful_count"]:
        blocking_reasons.append("headless import contains no successful normalized results")

    required_names = {"semantic_validation", "new_candidate_pool", "field_family_label_refresh", "headless_results"}
    missing_required = [
        name
        for name in sorted(required_names)
        if input_status.get(name, {}).get("status") in {"missing", "empty", "malformed"}
    ]
    if missing_required:
        blocking_reasons.append(f"missing or unusable Phase 1 sidecar input(s): {', '.join(missing_required)}")

    return {
        "evidence_status": "ok" if not missing_required else "partial",
        "semantic_validation": semantic,
        "new_candidate_pool": candidate_pool,
        "field_family_label_refresh": label_refresh,
        "headless_import": headless,
        "ready_for_generation_integration": not blocking_reasons,
        "blocking_reasons": _dedupe_sorted(blocking_reasons),
    }


def summarize_input_files_read(input_status: Dict[str, Dict[str, Any]]) -> List[str]:
    return [
        str(status["path"])
        for _, status in sorted(input_status.items())
        if status.get("status") in {"ok", "empty", "optional_missing"}
    ]


def summarize_input_file_counts(input_status: Dict[str, Dict[str, Any]]) -> Dict[str, int]:
    status_counts = _counter(status.get("status") for status in input_status.values())
    return {
        "total_inputs": len(input_status),
        "read_inputs": status_counts.get("ok", 0) + status_counts.get("empty", 0) + status_counts.get("optional_missing", 0),
        "ok_inputs": status_counts.get("ok", 0),
        "missing_inputs": status_counts.get("missing", 0),
        "optional_missing_inputs": status_counts.get("optional_missing", 0),
        "empty_inputs": status_counts.get("empty", 0),
        "malformed_inputs": status_counts.get("malformed", 0),
        "malformed_lines": sum(int(status.get("malformed_lines") or 0) for status in input_status.values()),
        "skipped_lines": sum(int(status.get("skipped_lines") or 0) for status in input_status.values()),
    }


def summarize_key_metrics(summaries: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    elite = summaries.get("elite_seed_summary") or {}
    family = summaries.get("family_memory_summary") or {}
    ab_pairs = summaries.get("ab_pair_summary") or {}
    ab_hybrids = summaries.get("ab_hybrid_summary") or {}
    feedback = summaries.get("failure_feedback_summary") or {}
    quality = summaries.get("ra_quality_summary") or {}
    settings = summaries.get("settings_evolution_summary") or {}
    combo = summaries.get("combo_candidate_summary") or {}
    sa = summaries.get("sa_readiness_summary") or {}
    audit = summaries.get("field_family_audit_summary") or {}
    settings_evidence = summaries.get("settings_variant_evidence_summary") or {}
    correlation = summaries.get("correlation_proxy_summary") or {}
    quantml = summaries.get("quantml_adapter_summary") or {}
    seed_diversity = summaries.get("seed_diversity_recommendation_summary") or {}
    phase1 = summaries.get("phase1_sidecar_summary") or {}
    semantic = phase1.get("semantic_validation") or {}
    candidate_pool = phase1.get("new_candidate_pool") or {}
    headless = phase1.get("headless_import") or {}
    return {
        "elite_seed_count": int(elite.get("seed_count") or 0),
        "family_count": int(family.get("family_count") or 0),
        "ab_pair_count": int(ab_pairs.get("pair_count") or 0),
        "ab_hybrid_candidate_count": int(ab_hybrids.get("hybrid_candidate_count") or 0),
        "feedback_count": int(feedback.get("feedback_count") or 0),
        "ra_quality_count": int(quality.get("total_scored") or 0),
        "settings_plan_count": int(settings.get("settings_plan_count") or 0),
        "combo_candidate_count": int(combo.get("combo_candidate_count") or 0),
        "sa_readiness_status": sa.get("readiness_status"),
        "field_family_old_unknown_count": int(audit.get("old_unknown_count") or 0),
        "field_family_reclassified_count": int(audit.get("reclassified_count") or 0),
        "field_family_remaining_unknown_count": int(audit.get("remaining_unknown_count") or 0),
        "field_family_unknown_risk_improved": bool(audit.get("unknown_family_risk_improved")),
        "settings_variant_evidence_status": settings_evidence.get("evidence_status"),
        "settings_variant_experiment_status": settings_evidence.get("experiment_status"),
        "settings_variant_overall_verdict": settings_evidence.get("overall_verdict"),
        "settings_variant_improved_ratio": settings_evidence.get("improved_ratio"),
        "settings_variant_completed_rows": int(settings_evidence.get("completed_rows") or 0),
        "settings_variant_improved_count": int(settings_evidence.get("improved_count") or 0),
        "correlation_proxy_status": correlation.get("proxy_status"),
        "correlation_total_seeds_analyzed": int(correlation.get("total_seeds_analyzed") or 0),
        "correlation_duplicate_count": int(correlation.get("duplicate_count") or 0),
        "correlation_near_duplicate_count": int(correlation.get("near_duplicate_count") or 0),
        "correlation_diversity_verdict": correlation.get("diversity_verdict"),
        "correlation_recommended_next_action": correlation.get("recommended_next_action"),
        "quantml_adapter_status": quantml.get("adapter_status"),
        "quantml_prototype_count": int(quantml.get("prototype_count") or 0),
        "quantml_external_field_count": int(quantml.get("external_field_count") or 0),
        "quantml_adapted_candidate_count": int(quantml.get("adapted_candidate_count") or 0),
        "quantml_high_priority_candidate_count": int(quantml.get("high_priority_candidate_count") or 0),
        "seed_diversity_total_recommendations": int(seed_diversity.get("total_recommendations") or 0),
        "seed_diversity_keep_core_seed_count": int(seed_diversity.get("keep_core_seed_count") or 0),
        "seed_diversity_mutate_light_count": int(seed_diversity.get("mutate_light_count") or 0),
        "seed_diversity_avoid_settings_scale_count": int(seed_diversity.get("avoid_settings_scale_count") or 0),
        "seed_diversity_reject_invalid_field_count": int(seed_diversity.get("reject_invalid_field_count") or 0),
        "phase1_semantic_pass_count": int(semantic.get("pass_count") or 0),
        "phase1_semantic_review_count": int(semantic.get("review_count") or 0),
        "phase1_semantic_blocked_count": int(semantic.get("blocked_count") or 0),
        "phase1_new_candidate_count": int(candidate_pool.get("candidate_count") or 0),
        "phase1_headless_successful_count": int(headless.get("successful_count") or 0),
        "phase1_headless_rejected_count": int(headless.get("rejected_count") or 0),
        "phase1_headless_timeout_count": int(headless.get("timeout_count") or 0),
        "phase1_headless_unknown_count": int(headless.get("unknown_count") or 0),
    }


def build_recommendations(
    *,
    summaries: Dict[str, Dict[str, Any]],
    input_status: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    operator_recommendations = _operator_recommendations(summaries["pattern_diagnosis_summary"])
    field_family_recommendations = _field_family_recommendations(
        summaries["pattern_diagnosis_summary"],
        summaries["elite_seed_summary"],
        summaries["combo_candidate_summary"],
    )
    failure_mode_recommendations = _failure_mode_recommendations(summaries["failure_feedback_summary"])
    generation_policy_hints = _generation_policy_hints(
        summaries=summaries,
        operator_recommendations=operator_recommendations,
        field_family_recommendations=field_family_recommendations,
    )
    blocking_issues = _blocking_issues(input_status)
    blocking_issues.extend(_recommendation_blocking_issues(summaries, generation_policy_hints))
    blocking_issues = _dedupe_sorted(blocking_issues)
    risk_warnings = _risk_warnings(input_status)
    risk_warnings.extend(_recommendation_risk_warnings(summaries, generation_policy_hints))
    risk_warnings = _dedupe_sorted(risk_warnings)
    next_actions = _recommended_next_actions(input_status, blocking_issues, summaries, generation_policy_hints)
    return {
        "operator_recommendations": operator_recommendations,
        "field_family_recommendations": field_family_recommendations,
        "failure_mode_recommendations": failure_mode_recommendations,
        "generation_policy_hints": generation_policy_hints,
        "blocking_issues": blocking_issues,
        "next_actions": next_actions,
        "risk_warnings": risk_warnings,
    }


def _operator_recommendations(pattern_summary: Dict[str, Any]) -> Dict[str, Any]:
    increase: List[Dict[str, Any]] = []
    reduce: List[Dict[str, Any]] = []
    stats = pattern_summary.get("operator_stats")
    if not isinstance(stats, dict):
        stats = {}
    heavy = {"ts_corr", "ts_covariance", "ts_regression"}
    for operator, raw in sorted(stats.items()):
        if not isinstance(raw, dict):
            continue
        avg_sharpe = _first_number(raw, ["avg_sharpe", "average_sharpe", "mean_sharpe"])
        positive_ratio = _safe_float(raw.get("positive_ratio"))
        count = _first_number(raw, ["count", "total", "sample_count"]) or 0
        item = {
            "operator": str(operator),
            "avg_sharpe": avg_sharpe,
            "positive_ratio": positive_ratio,
            "count": count,
        }
        if operator in heavy:
            reduce.append({**item, "reason": "heavy operator; keep capped unless evidence remains strong"})
        elif count >= 2 and ((avg_sharpe is not None and avg_sharpe > 0) or (positive_ratio is not None and positive_ratio >= 0.55)):
            increase.append({**item, "reason": "positive historical performance"})
        elif (avg_sharpe is not None and avg_sharpe < 0) or (positive_ratio is not None and positive_ratio < 0.45):
            reduce.append({**item, "reason": "weak historical performance"})
    return {
        "increase": sorted(increase, key=lambda item: (-(item.get("avg_sharpe") or 0), str(item["operator"]))),
        "reduce": sorted(reduce, key=lambda item: ((item.get("avg_sharpe") or 0), str(item["operator"]))),
        "heavy_operator_note": "Keep ts_corr/ts_covariance/ts_regression capped unless repeated evidence supports them.",
    }


def _field_family_recommendations(
    pattern_summary: Dict[str, Any],
    elite_summary: Dict[str, Any],
    combo_summary: Dict[str, Any],
) -> Dict[str, Any]:
    scores: Dict[str, Dict[str, Any]] = {}
    stats = pattern_summary.get("field_family_stats")
    if isinstance(stats, dict):
        for family, raw in sorted(stats.items()):
            if not isinstance(raw, dict):
                continue
            scores[str(family)] = {
                "field_family": str(family),
                "avg_sharpe": _first_number(raw, ["avg_sharpe", "average_sharpe", "mean_sharpe"]),
                "positive_ratio": _safe_float(raw.get("positive_ratio")),
                "count": _first_number(raw, ["count", "total", "sample_count"]) or 0,
                "elite_seed_count": 0,
                "combo_candidate_count": 0,
            }
    for family, count in (elite_summary.get("primary_field_family_distribution") or {}).items():
        scores.setdefault(str(family), {"field_family": str(family), "avg_sharpe": None, "positive_ratio": None, "count": 0, "elite_seed_count": 0, "combo_candidate_count": 0})
        scores[str(family)]["elite_seed_count"] = count
    for family, count in (combo_summary.get("field_family_distribution") or {}).items():
        scores.setdefault(str(family), {"field_family": str(family), "avg_sharpe": None, "positive_ratio": None, "count": 0, "elite_seed_count": 0, "combo_candidate_count": 0})
        scores[str(family)]["combo_candidate_count"] = count

    increase: List[Dict[str, Any]] = []
    reduce: List[Dict[str, Any]] = []
    for family, item in sorted(scores.items()):
        avg = item.get("avg_sharpe")
        positive_ratio = item.get("positive_ratio")
        count = item.get("count") or 0
        elite_count = item.get("elite_seed_count") or 0
        combo_count = item.get("combo_candidate_count") or 0
        if family.lower() == "unknown":
            reduce.append({**item, "reason": "unknown field family should not be promoted"})
        elif (count >= 2 and avg is not None and avg < 0) or (positive_ratio is not None and positive_ratio < 0.4):
            reduce.append({**item, "reason": "weak historical field-family performance"})
        elif elite_count > 0 or combo_count > 0 or (count >= 2 and avg is not None and avg > 0):
            reason = "elite/combo representation with acceptable evidence"
            if count and count < 2:
                reason = "present in elite/combo pool; sample size remains small"
            increase.append({**item, "reason": reason})
    return {
        "increase": sorted(increase, key=lambda item: (-(item.get("elite_seed_count") or 0), -(item.get("avg_sharpe") or 0), item["field_family"])),
        "reduce": sorted(reduce, key=lambda item: ((item.get("avg_sharpe") or 0), item["field_family"])),
        "sample_size_note": "Do not over-promote field families with small samples; use these as conservative hints only.",
    }


def _failure_mode_recommendations(feedback_summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    fix_map = {
        "low_sharpe": "Improve seed quality, change field family, and avoid weak repeated patterns.",
        "low_fitness": "Test conservative decay/settings variants and smooth noisy signals.",
        "high_turnover": "Increase decay and reduce reactive transformations.",
        "low_turnover": "Avoid overly static exposures; test shorter lookbacks or delta/rank variants.",
        "weight_concentration": "Test lower truncation and stronger neutralization.",
        "runtime_timeout": "Reduce heavy operators and expression complexity.",
        "malformed_expression": "Fix generator safety gates before scaling.",
        "unknown_operator": "Fix operator safety gates before scaling.",
    }
    recommendations = []
    for label, count in sorted((feedback_summary.get("label_distribution") or {}).items()):
        recommendations.append(
            {
                "failure_label": label,
                "count": count,
                "recommendation": fix_map.get(label, "Review raw messages and add a specific classifier or repair rule if repeated."),
            }
        )
    return recommendations


def _generation_policy_hints(
    *,
    summaries: Dict[str, Dict[str, Any]],
    operator_recommendations: Dict[str, Any],
    field_family_recommendations: Dict[str, Any],
) -> Dict[str, Any]:
    elite = summaries["elite_seed_summary"]
    feedback = summaries["failure_feedback_summary"]
    quality = summaries["ra_quality_summary"]
    settings = summaries["settings_evolution_summary"]
    sa = summaries["sa_readiness_summary"]
    combo = summaries["combo_candidate_summary"]
    hybrids = summaries["ab_hybrid_summary"]
    audit = summaries.get("field_family_audit_summary") or {}
    settings_evidence = summaries.get("settings_variant_evidence_summary") or {}
    correlation = summaries.get("correlation_proxy_summary") or {}
    seed_diversity = summaries.get("seed_diversity_recommendation_summary") or {}
    phase1 = summaries.get("phase1_sidecar_summary") or {}
    reasons: List[str] = []

    avg_quality = _safe_float(quality.get("average_quality_score"))
    avg_risk = _safe_float(quality.get("average_risk_score")) or 0.0
    total_scored = _safe_float(quality.get("total_scored")) or 0.0
    reject_count = _safe_float(quality.get("reject_count")) or 0.0
    reject_ratio = reject_count / total_scored if total_scored else 0.0
    feedback_count = _safe_float(feedback.get("feedback_count")) or 0.0
    severe_count = _safe_float(feedback.get("severe_labels_count")) or 0.0
    severe_ratio = severe_count / feedback_count if feedback_count else 0.0
    elite_count = _safe_float(elite.get("seed_count")) or 0.0
    resolved_count = _safe_float(hybrids.get("resolved_expression_not_null_count")) or 0.0
    hybrid_count = _safe_float(hybrids.get("hybrid_candidate_count")) or 0.0
    resolved_ratio = resolved_count / hybrid_count if hybrid_count else 0.0
    settings_count = _safe_float(settings.get("settings_plan_count")) or 0.0
    combo_count = _safe_float(combo.get("combo_candidate_count")) or 0.0
    old_unknown_count = _safe_float(audit.get("old_unknown_count")) or 0.0
    reclassified_count = _safe_float(audit.get("reclassified_count")) or 0.0
    remaining_unknown_count = _safe_float(audit.get("remaining_unknown_count")) or 0.0
    unknown_risk_improved = bool(audit.get("unknown_family_risk_improved"))
    invalid_fields = _dedupe_sorted(
        _invalid_field_names(settings_evidence)
        + _string_list(correlation.get("invalid_fields"))
        + _string_list(seed_diversity.get("invalid_fields"))
    )
    best_variants = _safe_list(settings_evidence.get("best_variants"))
    keep_core_seed_count = int(_safe_float(seed_diversity.get("keep_core_seed_count")) or 0)
    mutate_light_count = int(_safe_float(seed_diversity.get("mutate_light_count")) or 0)
    avoid_settings_scale_count = int(_safe_float(seed_diversity.get("avoid_settings_scale_count")) or 0)
    phase1_blocking_reasons = _string_list(phase1.get("blocking_reasons"))

    delay = False
    mutation_share = 0.08
    ab_hybrid_share = 0.04
    heavy_cap = 0.05

    if avg_quality is None or avg_quality < 0.45:
        delay = True
        mutation_share = min(mutation_share, 0.03)
        ab_hybrid_share = min(ab_hybrid_share, 0.02)
        reasons.append("quality scores are weak; expand diagnosis and seed pool before integration")
    if elite_count < 10:
        mutation_share = min(mutation_share, 0.03)
        reasons.append("elite seed pool is small; avoid large-scale mutation")
    if severe_ratio >= 0.2:
        delay = True
        mutation_share = min(mutation_share, 0.02)
        ab_hybrid_share = min(ab_hybrid_share, 0.01)
        heavy_cap = min(heavy_cap, 0.03)
        reasons.append("severe failure labels are high; fix safety gates first")
    if reject_ratio >= 0.25:
        delay = True
        mutation_share = min(mutation_share, 0.03)
        reasons.append("reject ratio is high; refine safety and quality gates")
    if sa.get("readiness_status") == "not_ready":
        reasons.append("SA readiness is not_ready; do not construct SuperAlpha")
    if settings_count:
        reasons.append("settings plans exist; run only a small settings variant experiment")
    if settings_evidence.get("experiment_status") == "weak":
        reasons.append("settings variant evidence is weak; settings variants should not be scaled")
        reasons.append("do not recommend Step 12 generation integration from settings evidence alone")
    if invalid_fields:
        reasons.append(f"exclude invalid fields from future candidate generation and settings variants: {', '.join(invalid_fields)}")
    if len(best_variants) == 1:
        queue_id = best_variants[0].get("queue_id") if isinstance(best_variants[0], dict) else None
        label = f" {queue_id}" if queue_id else ""
        reasons.append(f"retain settings variant{label} as observe_or_light_mutation only")
    if seed_diversity.get("recommendation_status") == "ok" and keep_core_seed_count == 0:
        reasons.append("correlation proxy found zero keep_core_seed recommendations; do not recommend Step 12")
    if mutate_light_count > 0:
        reasons.append("seed diversity recommendations include mutate_light candidates; prioritize seed_quality_improvement")
    if avoid_settings_scale_count > 0:
        reasons.append("seed diversity recommendations include avoid_settings_scale candidates; do not expand settings variants")
    if correlation.get("diversity_verdict") == "diverse_enough_for_analysis":
        reasons.append("correlation proxy says structural duplication is not the primary blocker")
    if hybrid_count and resolved_count == 0:
        reasons.append("A-B hybrids are planned_only with null resolved expressions; keep them as planning only")
    if resolved_ratio > 0.5:
        delay = True
        ab_hybrid_share = 0.0
        reasons.append("many A-B hybrids have resolved expressions; review safety before integration")
    if combo_count < 10:
        reasons.append("combo candidates are few; SA construction remains borderline or not ready")
    if avg_risk > 0.6:
        delay = True
        reasons.append("average risk score is high")
    unknown_family_blocking_severity = "not_audited"
    if audit.get("audit_status") == "ok":
        unknown_family_blocking_severity = "mild_warning" if remaining_unknown_count > 0 else "resolved"
        if unknown_risk_improved and reclassified_count >= max(10.0, old_unknown_count * 0.25):
            reasons.append("field family audit significantly reduced unknown-family coverage risk")
        if remaining_unknown_count > 0:
            reasons.append("field family audit still has remaining unknowns; keep a mild warning and rerun Step 11")
        else:
            reasons.append("field family audit found no remaining unknown-family records; rerun Step 11")
    if phase1_blocking_reasons:
        delay = True
        mutation_share = min(mutation_share, 0.03)
        ab_hybrid_share = min(ab_hybrid_share, 0.01)
        for reason in phase1_blocking_reasons:
            reasons.append(f"Phase 1 sidecar evidence is not ready for integration: {reason}")
    if not delay and elite_count >= 10 and avg_quality is not None and avg_quality >= 0.45 and severe_ratio < 0.2:
        reasons.append("major sidecars are present and risk appears manageable; prepare Memory-Aware Generation Policy v1")

    return {
        "increase_operators": [item["operator"] for item in operator_recommendations.get("increase", [])[:5]],
        "reduce_operators": [item["operator"] for item in operator_recommendations.get("reduce", [])[:5]],
        "increase_field_families": [item["field_family"] for item in field_family_recommendations.get("increase", [])[:5]],
        "reduce_field_families": [item["field_family"] for item in field_family_recommendations.get("reduce", [])[:5]],
        "suggested_mutation_share": round(mutation_share, 3),
        "suggested_ab_hybrid_share": round(ab_hybrid_share, 3),
        "suggested_heavy_operator_cap": round(heavy_cap, 3),
        "delay_generation_integration": delay,
        "unknown_family_blocking_severity": unknown_family_blocking_severity,
        "reasons": _dedupe_sorted(reasons),
    }


def _recommendation_blocking_issues(
    summaries: Dict[str, Dict[str, Any]],
    generation_policy_hints: Dict[str, Any],
) -> List[str]:
    issues: List[str] = []
    feedback = summaries["failure_feedback_summary"]
    quality = summaries["ra_quality_summary"]
    sa = summaries["sa_readiness_summary"]
    phase1 = summaries.get("phase1_sidecar_summary") or {}
    feedback_count = _safe_float(feedback.get("feedback_count")) or 0.0
    severe_count = _safe_float(feedback.get("severe_labels_count")) or 0.0
    total_scored = _safe_float(quality.get("total_scored")) or 0.0
    reject_count = _safe_float(quality.get("reject_count")) or 0.0
    if feedback_count and severe_count / feedback_count >= 0.2:
        issues.append("severe failure labels are high; fix safety gates before scaling")
    if total_scored and reject_count / total_scored >= 0.25:
        issues.append("reject ratio is high; refine safety and quality gates before integration")
    if sa.get("readiness_status") == "not_ready":
        issues.append("SA readiness is not_ready; do not construct SuperAlpha")
    if phase1.get("blocking_reasons"):
        issues.append("Phase 1 sidecar evidence is not ready for generation integration")
    if generation_policy_hints.get("delay_generation_integration"):
        issues.append("generation integration should remain delayed")
    return issues


def _recommendation_risk_warnings(
    summaries: Dict[str, Dict[str, Any]],
    generation_policy_hints: Dict[str, Any],
) -> List[str]:
    warnings: List[str] = []
    hybrids = summaries["ab_hybrid_summary"]
    settings = summaries["settings_evolution_summary"]
    combo = summaries["combo_candidate_summary"]
    sa = summaries["sa_readiness_summary"]
    audit = summaries.get("field_family_audit_summary") or {}
    settings_evidence = summaries.get("settings_variant_evidence_summary") or {}
    correlation = summaries.get("correlation_proxy_summary") or {}
    seed_diversity = summaries.get("seed_diversity_recommendation_summary") or {}
    phase1 = summaries.get("phase1_sidecar_summary") or {}
    invalid_fields = _dedupe_sorted(
        _invalid_field_names(settings_evidence)
        + _string_list(correlation.get("invalid_fields"))
        + _string_list(seed_diversity.get("invalid_fields"))
    )
    if hybrids.get("resolved_expression_warning"):
        warnings.append("A-B hybrid resolved expressions are populated often; review before any integration")
    elif hybrids.get("hybrid_candidate_count") and not hybrids.get("resolved_expression_not_null_count"):
        warnings.append("A-B hybrids are planning-only; do not submit them directly")
    if settings.get("settings_plan_count"):
        warnings.append("Settings plans exist; run only a small selected experiment, not the full plan")
    if combo.get("combo_candidate_count", 0) < 10:
        warnings.append("Combo candidates are fewer than the usual SA minimum of 10")
    if sa.get("readiness_status") == "not_ready":
        warnings.append("Do not construct SuperAlpha while readiness is not_ready")
    if generation_policy_hints.get("delay_generation_integration"):
        warnings.append("Do not enable full evolutionary generation yet")
    if audit.get("remaining_unknown_count"):
        warnings.append("Field family audit has remaining unknowns; keep as a mild warning and rerun Step 11 policy.")
    if settings_evidence.get("experiment_status") == "weak":
        warnings.append("Settings variant evidence is weak; settings variants should not be scaled")
        warnings.append("Do not recommend Step 12 generation integration from settings evidence alone")
    if len(_safe_list(settings_evidence.get("best_variants"))) == 1:
        warnings.append("Only one settings variant should be retained, and only as observe_or_light_mutation evidence")
    if seed_diversity.get("recommendation_status") == "ok" and not seed_diversity.get("keep_core_seed_count"):
        warnings.append("Correlation proxy found zero keep_core_seed candidates; do not recommend Step 12")
    if seed_diversity.get("avoid_settings_scale_count"):
        warnings.append("Seed diversity recommendations include avoid_settings_scale; do not expand settings variants")
    if seed_diversity.get("mutate_light_count"):
        warnings.append("Seed diversity recommendations point to seed quality improvement before broader integration")
    if correlation.get("diversity_verdict") == "diverse_enough_for_analysis":
        warnings.append("Structural duplication is not the primary blocker in the current seed pool")
    for reason in _string_list(phase1.get("blocking_reasons")):
        warnings.append(f"Phase 1 sidecar caution: {reason}")
    warnings.extend(_string_list(correlation.get("risk_warnings")))
    if invalid_fields:
        warnings.append(f"Exclude invalid fields from future candidate generation and settings variants: {', '.join(invalid_fields)}")
    warnings.append("Structural diversity is not real self-correlation")
    warnings.append("Do not create generation_policy.json in Step 9")
    return warnings


def _recommended_next_actions(
    input_status: Dict[str, Dict[str, Any]],
    blocking_issues: Sequence[str],
    summaries: Dict[str, Dict[str, Any]],
    generation_policy_hints: Dict[str, Any],
) -> List[str]:
    base_blockers = _blocking_issues(input_status)
    if base_blockers:
        return ["Fix malformed JSON report inputs before using recommendations."]
    optional_inputs = {"settings_evidence", "correlation_proxy", "seed_diversity"}
    missing_or_empty = [
        name
        for name, status in sorted(input_status.items())
        if name not in optional_inputs and status.get("status") in {"missing", "empty"}
    ]
    if missing_or_empty:
        return ["Generate or refresh missing sidecar inputs before applying research-state recommendations."]

    actions: List[str] = []
    if generation_policy_hints.get("delay_generation_integration"):
        actions.append("Keep generation integration delayed; address blocking quality and safety issues first.")
    else:
        actions.append("Implement Memory-Aware Generation Policy v1 as the next sidecar-only step; do not create generation_policy.json in Step 9.")
    if summaries["settings_evolution_summary"].get("settings_plan_count"):
        actions.append("Select a small high-priority settings variant experiment; do not run all settings plans at once.")
    if summaries["sa_readiness_summary"].get("readiness_status") == "not_ready":
        actions.append("Do not construct SuperAlpha; expand and diversify Regular Alpha candidates first.")
    elif summaries["sa_readiness_summary"].get("readiness_status") in {"ready", "borderline"}:
        actions.append("Keep SuperAlpha preparation analysis-only until correlation and robustness evidence improves.")
    if summaries["ab_hybrid_summary"].get("hybrid_candidate_count"):
        actions.append("Keep A-B hybrids as planned-only records until a safe resolver is explicitly implemented.")
    audit = summaries.get("field_family_audit_summary") or {}
    if audit.get("audit_status") == "ok" and audit.get("step11_should_rerun"):
        actions.append("Rerun Step 11 Generation Policy so unknown-family risk reflects the latest classifier audit.")
    settings_evidence = summaries.get("settings_variant_evidence_summary") or {}
    if settings_evidence.get("experiment_status") == "weak":
        actions.append("Do not scale settings variants; retain only observe_or_light_mutation evidence from the best variant.")
        actions.append("Prioritize correlation proxy / seed quality improvement before another settings-variant scale-up.")
    correlation = summaries.get("correlation_proxy_summary") or {}
    seed_diversity = summaries.get("seed_diversity_recommendation_summary") or {}
    if seed_diversity.get("recommendation_status") == "ok" and not seed_diversity.get("keep_core_seed_count"):
        actions.append("Do not proceed to Step 12; no keep_core_seed candidates were confirmed by seed diversity recommendations.")
    if seed_diversity.get("mutate_light_count") or correlation.get("recommended_next_action") == "seed_quality_improvement":
        actions.append("Run Seed Quality Improvement Planner before Step 12 or broader generation integration.")
    if correlation.get("diversity_verdict") == "diverse_enough_for_analysis":
        actions.append("Treat structural duplication as secondary; focus on seed quality improvement.")
    phase1 = summaries.get("phase1_sidecar_summary") or {}
    if phase1.get("blocking_reasons"):
        actions.append("Keep Phase 1 outputs sidecar-only; improve semantic pass rate, candidate volume, and headless outcomes before generation integration.")
    if not actions:
        actions.append("Continue collecting sidecar evidence before generation integration.")
    return _dedupe_sorted(actions)


def write_json(path: str | Path, payload: Dict[str, Any]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, out_path)
    except PermissionError:
        out_path.write_text(text, encoding="utf-8")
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


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build minimal unified research state report scaffold.")
    parser.add_argument("--pattern", default=str(DEFAULTS["pattern"]))
    parser.add_argument("--elite-pool", default=str(DEFAULTS["elite_pool"]))
    parser.add_argument("--family-memory", default=str(DEFAULTS["family_memory"]))
    parser.add_argument("--ab-pairs", default=str(DEFAULTS["ab_pairs"]))
    parser.add_argument("--ab-hybrids", default=str(DEFAULTS["ab_hybrids"]))
    parser.add_argument("--feedback", default=str(DEFAULTS["feedback"]))
    parser.add_argument("--quality", default=str(DEFAULTS["quality"]))
    parser.add_argument("--settings-plan", default=str(DEFAULTS["settings_plan"]))
    parser.add_argument("--sa-report", default=str(DEFAULTS["sa_report"]))
    parser.add_argument("--combo-candidates", default=str(DEFAULTS["combo_candidates"]))
    parser.add_argument("--field-family-audit", default=str(DEFAULTS["field_family_audit"]))
    parser.add_argument("--settings-evidence", default=str(DEFAULTS["settings_evidence"]))
    parser.add_argument("--correlation-proxy", default=str(DEFAULTS["correlation_proxy"]))
    parser.add_argument("--quantml-adapter", default=str(DEFAULTS["quantml_adapter"]))
    parser.add_argument("--seed-diversity", default=str(DEFAULTS["seed_diversity"]))
    parser.add_argument("--semantic-validation", default=str(DEFAULTS["semantic_validation"]))
    parser.add_argument("--new-candidate-pool", default=str(DEFAULTS["new_candidate_pool"]))
    parser.add_argument("--field-family-label-refresh", default=str(DEFAULTS["field_family_label_refresh"]))
    parser.add_argument("--headless-results", default=str(DEFAULTS["headless_results"]))
    parser.add_argument("--report-out", default=str(DEFAULTS["report_out"]))
    parser.add_argument("--summary-out", default=str(DEFAULTS["summary_out"]))
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)

    paths = {
        "pattern": args.pattern,
        "elite_pool": args.elite_pool,
        "family_memory": args.family_memory,
        "ab_pairs": args.ab_pairs,
        "ab_hybrids": args.ab_hybrids,
        "feedback": args.feedback,
        "quality": args.quality,
        "settings_plan": args.settings_plan,
        "sa_report": args.sa_report,
        "combo_candidates": args.combo_candidates,
        "field_family_audit": args.field_family_audit,
        "settings_evidence": args.settings_evidence,
        "correlation_proxy": args.correlation_proxy,
        "quantml_adapter": args.quantml_adapter,
        "seed_diversity": args.seed_diversity,
        "semantic_validation": args.semantic_validation,
        "new_candidate_pool": args.new_candidate_pool,
        "field_family_label_refresh": args.field_family_label_refresh,
        "headless_results": args.headless_results,
    }
    report = build_research_state_report(paths=paths, seed=args.seed)
    write_json(args.report_out, report)
    write_text(args.summary_out, render_markdown_summary(report))
    print(f"Research state report written: {args.report_out}")
    print(f"Research state summary written: {args.summary_out}")
    return 0


def generated_at(seed: Optional[int]) -> str:
    if seed is not None:
        return "1970-01-01T00:00:00+00:00"
    return datetime.now(timezone.utc).isoformat()


def _safe_float(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _dedupe_sorted(values: Sequence[str]) -> List[str]:
    return sorted({str(value) for value in values if value})


def _first_number(payload: Dict[str, Any], keys: Sequence[str]) -> Optional[float]:
    for key in keys:
        value = _safe_float(payload.get(key))
        if value is not None:
            return value
    return None


def _average(values: Sequence[float]) -> Optional[float]:
    if not values:
        return None
    return round(sum(values) / len(values), 6)


def _counter(values: Any) -> Dict[str, int]:
    if isinstance(values, dict):
        iterable = values.values()
    else:
        iterable = values
    counter: Counter[str] = Counter()
    for value in iterable:
        if value in (None, ""):
            continue
        counter[str(value)] += 1
    return {key: counter[key] for key in sorted(counter)}


def _top_counter(values: Any, limit: int = 10) -> Dict[str, int]:
    counts = _counter(values)
    return {
        key: value
        for key, value in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:limit]
    }


def _safe_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _string_list(value: Any) -> List[str]:
    return [str(item) for item in _safe_list(value) if item not in (None, "")]


def _safe_mapping(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): value[key] for key in sorted(value)}
    if isinstance(value, list):
        return value
    return {}


def _top_records(records: Sequence[Dict[str, Any]], metric: str, limit: int = 10) -> List[Dict[str, Any]]:
    sortable = [record for record in records if _safe_float(record.get(metric)) is not None]
    ranked = sorted(
        sortable,
        key=lambda record: (
            -(_safe_float(record.get(metric)) or 0.0),
            str(record.get("alpha_id") or ""),
            str(record.get("source_row_id") or ""),
            str(record.get("expression") or record.get("template") or ""),
        ),
    )
    return [_compact_alpha_record(record) for record in ranked[:limit]]


def _compact_alpha_record(record: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "source_row_id": record.get("source_row_id"),
        "alpha_id": record.get("alpha_id"),
        "expression": record.get("expression") or record.get("template"),
        "sharpe": _safe_float(record.get("sharpe")),
        "quality_score": _safe_float(record.get("quality_score")),
        "primary_field_family": record.get("primary_field_family"),
        "structure_family_key": record.get("structure_family_key"),
    }


def _top_seed_recommendations(records: Sequence[Dict[str, Any]], limit: int = 10) -> List[Dict[str, Any]]:
    ranked = sorted(
        records,
        key=lambda record: (
            -(_safe_float(record.get("quality_score")) or 0.0),
            -(_safe_float(record.get("sharpe")) or 0.0),
            str(record.get("alpha_id") or record.get("seed_key") or ""),
        ),
    )
    return [_compact_seed_recommendation(record) for record in ranked[:limit]]


def _compact_seed_recommendation(record: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "alpha_id": record.get("alpha_id"),
        "seed_key": record.get("seed_key"),
        "recommendation": record.get("recommendation"),
        "quality_score": _safe_float(record.get("quality_score")),
        "sharpe": _safe_float(record.get("sharpe")),
        "risk_score": _safe_float(record.get("risk_score")),
        "primary_field_family": record.get("primary_field_family"),
        "invalid_fields": _string_list(record.get("invalid_fields")),
    }


def _family_key(record: Dict[str, Any]) -> str:
    return str(record.get("structure_family_key") or record.get("family_key") or "")


def _family_record(record: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "structure_family_key": record.get("structure_family_key") or record.get("family_key"),
        "count": _safe_float(record.get("count")),
        "avg_sharpe": _safe_float(record.get("avg_sharpe")),
        "best_sharpe": _safe_float(record.get("best_sharpe")),
        "worst_sharpe": _safe_float(record.get("worst_sharpe")),
        "primary_field_family": record.get("primary_field_family"),
        "recommendation": record.get("recommendation"),
    }


def _unsafe_auto_flag_count(records: Sequence[Dict[str, Any]]) -> int:
    return sum(1 for record in records if bool(record.get("auto_submit_allowed")) or bool(record.get("auto_simulate_allowed")))


def _field_family_from_headless_record(record: Dict[str, Any]) -> Optional[str]:
    family = record.get("field_family")
    if family:
        return str(family)
    raw_payload = record.get("raw_payload")
    if isinstance(raw_payload, dict) and raw_payload.get("field_family"):
        return str(raw_payload["field_family"])
    return None


def _markdown_bullets(items: Sequence[str]) -> List[str]:
    if not items:
        return ["- None identified."]
    return [f"- {item}" for item in items]


def _markdown_recommendation_bullets(items: Any, prefix: Optional[str] = None) -> List[str]:
    if not items:
        return ["- None identified."]
    lines = []
    for item in items:
        if isinstance(item, dict):
            name = item.get("operator") or item.get("field_family") or item.get("pattern") or "unknown"
            reason = item.get("reason") or "conservative evidence-based hint"
            label = f"{prefix} {name}" if prefix else str(name)
            lines.append(f"- {label}: {reason}")
        else:
            label = f"{prefix} {item}" if prefix else str(item)
            lines.append(f"- {label}")
    return lines


def _markdown_counter(counter: Any) -> List[str]:
    if not isinstance(counter, dict) or not counter:
        return ["- None."]
    return [f"- {key}: {counter[key]}" for key in sorted(counter)]


def _compact_settings_patterns(value: Any) -> List[Dict[str, Any]]:
    patterns: List[Dict[str, Any]] = []
    for item in _safe_list(value):
        if not isinstance(item, dict):
            continue
        pattern = item.get("settings_pattern")
        if not pattern:
            continue
        patterns.append(
            {
                "settings_pattern": pattern,
                "improved_count": int(_safe_float(item.get("improved_count")) or 0),
                "worse_count": int(_safe_float(item.get("worse_count")) or 0),
                "mixed_count": int(_safe_float(item.get("mixed_count")) or 0),
                "insufficient_count": int(_safe_float(item.get("insufficient_count")) or 0),
                "queue_ids": _string_list(item.get("queue_ids")),
                "support_level": item.get("support_level"),
                "reject_reason": item.get("reject_reason"),
                "recommended_action": item.get("recommended_action"),
            }
        )
    return patterns


def _compact_invalid_fields(value: Any) -> List[Dict[str, Any]]:
    fields: List[Dict[str, Any]] = []
    for item in _safe_list(value):
        if isinstance(item, dict):
            field = item.get("field")
            if not field:
                continue
            fields.append(
                {
                    "field": field,
                    "count": int(_safe_float(item.get("count")) or 0),
                    "queue_ids": _string_list(item.get("queue_ids")),
                    "alpha_ids": _string_list(item.get("alpha_ids")),
                    "recommended_action": item.get("recommended_action"),
                }
            )
        elif item:
            fields.append({"field": str(item), "count": 0, "queue_ids": [], "alpha_ids": [], "recommended_action": None})
    return fields


def _compact_settings_variants(value: Any) -> List[Dict[str, Any]]:
    variants: List[Dict[str, Any]] = []
    for item in _safe_list(value):
        if not isinstance(item, dict):
            continue
        variants.append(
            {
                "queue_id": item.get("queue_id"),
                "alpha_id": item.get("alpha_id"),
                "source_run_plan_id": item.get("source_run_plan_id"),
                "recommended_action": item.get("recommended_action"),
                "variant_sharpe": _safe_float(item.get("variant_sharpe")),
                "variant_fitness": _safe_float(item.get("variant_fitness")),
                "proposed_settings": _safe_mapping(item.get("proposed_settings")),
            }
        )
    return variants


def _invalid_field_names(settings_evidence: Dict[str, Any]) -> List[str]:
    names = []
    for item in _safe_list(settings_evidence.get("invalid_fields")):
        if isinstance(item, dict) and item.get("field"):
            names.append(str(item["field"]))
        elif item:
            names.append(str(item))
    return _dedupe_sorted(names)


def _markdown_settings_pattern_bullets(items: Any) -> List[str]:
    patterns = _safe_list(items)
    if not patterns:
        return ["- None."]
    lines = []
    for item in patterns:
        if not isinstance(item, dict):
            continue
        detail = item.get("support_level") or item.get("reject_reason") or item.get("recommended_action") or "observe_only"
        lines.append(f"- {item.get('settings_pattern')}: {detail}")
    return lines or ["- None."]


def _markdown_seed_candidate_bullets(items: Any) -> List[str]:
    candidates = _safe_list(items)
    if not candidates:
        return ["- None."]
    lines = []
    for item in candidates:
        if not isinstance(item, dict):
            continue
        alpha_id = item.get("alpha_id") or item.get("seed_key") or "unknown"
        recommendation = item.get("recommendation") or "unknown"
        quality = item.get("quality_score")
        sharpe = item.get("sharpe")
        lines.append(f"- {alpha_id}: {recommendation}, quality_score={quality}, sharpe={sharpe}")
    return lines or ["- None."]


def _markdown_quantml_candidate_bullets(items: Any) -> List[str]:
    candidates = _safe_list(items)
    if not candidates:
        return ["- None."]
    lines = []
    for item in candidates:
        if not isinstance(item, dict):
            continue
        candidate_id = item.get("candidate_id") or "unknown"
        score = item.get("priority_score")
        template = item.get("source_template_id") or "unknown"
        expression = item.get("adapted_expression") or ""
        lines.append(f"- {candidate_id}: template={template}, priority_score={score}, expression={expression}")
    return lines or ["- None."]


def _what_is_working(report: Dict[str, Any]) -> List[str]:
    items: List[str] = []
    elite = report.get("elite_seed_summary") or {}
    quality = report.get("ra_quality_summary") or {}
    sa = report.get("sa_readiness_summary") or {}
    hybrids = report.get("ab_hybrid_summary") or {}
    if (elite.get("seed_count") or 0) > 0:
        items.append(f"Elite seed pool has {elite.get('seed_count')} sidecar seed records.")
    if (quality.get("elite_seed_candidate_count") or 0) > 0:
        items.append(f"RA quality gate found {quality.get('elite_seed_candidate_count')} elite seed candidates.")
    if sa.get("readiness_status") in {"ready", "borderline"}:
        items.append(f"SA readiness is {sa.get('readiness_status')} for analysis-only preparation.")
    if hybrids.get("hybrid_candidate_count") and not hybrids.get("resolved_expression_not_null_count"):
        items.append("A-B hybrid records remain planned-only with no resolved expressions.")
    return items


def _what_is_weak(report: Dict[str, Any]) -> List[str]:
    items: List[str] = []
    quality = report.get("ra_quality_summary") or {}
    feedback = report.get("failure_feedback_summary") or {}
    hints = report.get("generation_policy_hints") or {}
    if quality.get("reject_count"):
        items.append(f"Reject count is {quality.get('reject_count')} across scored RA records.")
    if feedback.get("severe_labels_count"):
        items.append(f"Severe feedback labels appear {feedback.get('severe_labels_count')} time(s).")
    if hints.get("delay_generation_integration"):
        items.append("Generation integration should remain delayed.")
    settings_evidence = report.get("settings_variant_evidence_summary") or {}
    if settings_evidence.get("experiment_status") == "weak":
        items.append("Settings variant evidence is weak and should not be scaled.")
    return items


def _do_not_do_warnings(report: Dict[str, Any]) -> List[str]:
    hints = report.get("generation_policy_hints") or {}
    sa = report.get("sa_readiness_summary") or {}
    warnings = [
        "Do not run all settings variants at once.",
        "Do not treat structural diversity as real self-correlation.",
        "Do not create generation_policy.json in Step 9.",
    ]
    if hints.get("delay_generation_integration"):
        warnings.append("Do not enable full evolutionary generation yet while risk is high.")
    else:
        warnings.append("Do not enable full evolutionary generation directly; build the policy sidecar first.")
    settings_evidence = report.get("settings_variant_evidence_summary") or {}
    if settings_evidence.get("experiment_status") == "weak":
        warnings.append("Do not scale settings variants from weak evidence.")
        warnings.append("Do not recommend Step 12 generation integration from settings evidence alone.")
    if sa.get("readiness_status") == "not_ready":
        warnings.append("Do not construct SuperAlpha while readiness is not_ready.")
    return warnings


def _base_status(path: Path) -> Dict[str, Any]:
    return {
        "path": str(path),
        "status": "unknown",
        "record_count": 0,
        "malformed_lines": 0,
        "skipped_lines": 0,
    }


def _blocking_issues(input_status: Dict[str, Dict[str, Any]]) -> List[str]:
    issues = []
    for name, status in sorted(input_status.items()):
        if status.get("status") == "malformed":
            issues.append(f"{name} is malformed")
    return issues


def _risk_warnings(input_status: Dict[str, Dict[str, Any]]) -> List[str]:
    warnings = []
    for name, status in sorted(input_status.items()):
        if status.get("status") in {"missing", "empty"}:
            warnings.append(f"{name} is {status['status']}")
        if status.get("malformed_lines"):
            warnings.append(f"{name} skipped {status['malformed_lines']} malformed JSONL line(s)")
    return warnings


def _next_actions(input_status: Dict[str, Dict[str, Any]], blocking_issues: Sequence[str]) -> List[str]:
    if blocking_issues:
        return ["Fix malformed JSON report inputs before expanding summaries."]
    missing_or_empty = [name for name, status in sorted(input_status.items()) if status.get("status") in {"missing", "empty"}]
    if missing_or_empty:
        return ["Generate or refresh missing sidecar inputs before full research-state summarization."]
    return ["Expand research state report summaries in the next sub-step."]


if __name__ == "__main__":
    raise SystemExit(main())
