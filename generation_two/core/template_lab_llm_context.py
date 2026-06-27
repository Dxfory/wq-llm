"""Build compact LLM-ready context from Template Lab dashboard artifacts.

P7B is a read-only sidecar packaging layer. It consumes P7 dashboard outputs and
leaderboards, then writes concise context for a future P8A proposal system. It
does not call APIs, LLMs, submit/poll simulations, access credentials, or write
databases.
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


DEFAULT_DASHBOARD_JSON = Path("generation_two/memory/template_lab_mining_dashboard.json")
DEFAULT_DASHBOARD_MD = Path("generation_two/reports/template_lab_mining_dashboard.md")
DEFAULT_GLOBAL_RESULTS = Path("generation_two/memory/template_lab_global_results.csv")
DEFAULT_TEMPLATE_LEADERBOARD = Path("generation_two/memory/template_lab_template_leaderboard.csv")
DEFAULT_FIELD_LEADERBOARD = Path("generation_two/memory/template_lab_field_leaderboard.csv")
DEFAULT_TRANSFORM_LEADERBOARD = Path("generation_two/memory/template_lab_transform_leaderboard.csv")
DEFAULT_AUTO_LOOP_STATE = Path("generation_two/memory/template_lab_auto_loop_state.json")
DEFAULT_AUTO_LOOP_SUMMARY = Path("generation_two/reports/template_lab_auto_loop_summary.md")
DEFAULT_OUT_JSON = Path("generation_two/memory/template_lab_llm_context.json")
DEFAULT_OUT_MD = Path("generation_two/reports/template_lab_llm_context.md")

SAMPLE_COLUMNS = (
    "queue_id",
    "chunk_id",
    "template_id",
    "alpha_id",
    "expression",
    "sharpe",
    "fitness",
    "returns",
    "turnover",
    "drawdown",
    "margin",
    "quality_decision",
    "quality_reason",
)
KNOWN_OPERATORS = {
    "abs",
    "add",
    "decay_linear",
    "divide",
    "greater",
    "less",
    "log",
    "multiply",
    "rank",
    "sqrt",
    "subtract",
    "ts_delta",
    "ts_max",
    "ts_mean",
    "ts_min",
    "ts_rank",
    "ts_std_dev",
    "ts_sum",
    "ts_zscore",
}


def build_template_lab_llm_context(
    *,
    dashboard_json: str | Path = DEFAULT_DASHBOARD_JSON,
    dashboard_md: str | Path = DEFAULT_DASHBOARD_MD,
    global_results: str | Path = DEFAULT_GLOBAL_RESULTS,
    template_leaderboard: str | Path = DEFAULT_TEMPLATE_LEADERBOARD,
    field_leaderboard: str | Path = DEFAULT_FIELD_LEADERBOARD,
    transform_leaderboard: str | Path = DEFAULT_TRANSFORM_LEADERBOARD,
    auto_loop_state: str | Path = DEFAULT_AUTO_LOOP_STATE,
    auto_loop_summary: str | Path = DEFAULT_AUTO_LOOP_SUMMARY,
    top_n: int = 10,
    min_evidence: int = 3,
    generated_at: str | None = None,
) -> dict[str, Any]:
    dashboard_path = Path(dashboard_json)
    global_path = Path(global_results)
    if not dashboard_path.exists():
        raise FileNotFoundError(f"Missing required dashboard JSON: {dashboard_path}")
    if not global_path.exists():
        raise FileNotFoundError(f"Missing required global results CSV: {global_path}")

    dashboard = _load_json(dashboard_path)
    global_rows = _load_csv(global_path)
    template_rows = _load_csv(Path(template_leaderboard))
    field_rows = _load_csv(Path(field_leaderboard))
    transform_rows = _load_csv(Path(transform_leaderboard))
    auto_state = _load_json(Path(auto_loop_state))
    auto_summary_text = _read_text(Path(auto_loop_summary))
    warnings = _input_warnings(
        [
            Path(dashboard_md),
            Path(template_leaderboard),
            Path(field_leaderboard),
            Path(transform_leaderboard),
            Path(auto_loop_state),
            Path(auto_loop_summary),
        ]
    )
    generated_at = generated_at or datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    top_n = max(1, top_n)
    min_evidence = max(1, min_evidence)

    executive = dashboard.get("executive_summary") if isinstance(dashboard.get("executive_summary"), dict) else {}
    recommendation = dashboard.get("recommendation") if isinstance(dashboard.get("recommendation"), dict) else {}
    current_run_state = dashboard.get("current_run_state") if isinstance(dashboard.get("current_run_state"), dict) else {}
    hygiene = dashboard.get("risk_hygiene") if isinstance(dashboard.get("risk_hygiene"), dict) else {}
    metadata = {
        "generated_at": generated_at,
        "source_dashboard_path": str(dashboard_path),
        "source_global_results_path": str(global_path),
        "source_template_leaderboard_path": str(template_leaderboard),
        "source_field_leaderboard_path": str(field_leaderboard),
        "source_transform_leaderboard_path": str(transform_leaderboard),
        "total_candidates_observed": _int(executive.get("total_unique_queue_ids_observed")),
        "simulation_successes": _int(executive.get("simulation_successes")),
        "quality_reject_count": _int(executive.get("quality_reject_count")),
        "submit_review_count": _int(executive.get("submit_review_count")),
        "unknown_review_count": _int(executive.get("unknown_review_count")),
        "best_sharpe": _number(executive.get("best_sharpe")),
        "best_fitness": _number(executive.get("best_fitness")),
        "current_chunk": _text(current_run_state.get("current_chunk") or auto_state.get("current_chunk")),
        "recommended_next_command": _text(recommendation.get("next_command") or current_run_state.get("next_recommended_command")),
    }
    current_system_state = _build_current_system_state(
        metadata=metadata,
        executive=executive,
        current_run_state=current_run_state,
        hygiene=hygiene,
        recommendation=recommendation,
        auto_state=auto_state,
        auto_summary_text=auto_summary_text,
    )
    top_samples = {
        "top_by_sharpe": _top_rows(global_rows, "sharpe", top_n, reverse=True),
        "top_by_fitness": _top_rows(global_rows, "fitness", top_n, reverse=True),
        "top_by_returns": _top_rows(global_rows, "returns", top_n, reverse=True),
        "worst_by_sharpe": _top_rows(global_rows, "sharpe", top_n, reverse=False),
    }
    template_summary = _build_template_summary(template_rows, min_evidence=min_evidence)
    field_summary = _build_signal_summary(field_rows, min_evidence=min_evidence, kind="field")
    transform_summary = _build_transform_window_summary(transform_rows, min_evidence=min_evidence)
    failure_patterns = _build_failure_patterns(global_rows)
    hypotheses = _build_hypotheses(template_summary, field_summary, transform_summary, top_samples, min_evidence)
    avoid_list = _build_avoid_list(template_summary, field_summary, transform_summary, failure_patterns, min_evidence)
    machine = _build_machine_recommendations(
        current_system_state=current_system_state,
        template_summary=template_summary,
        field_summary=field_summary,
        transform_summary=transform_summary,
        global_rows=global_rows,
        avoid_list=avoid_list,
    )
    brief = _build_llm_task_brief(metadata, current_system_state, hypotheses, avoid_list)

    return {
        "schema_version": "1.0",
        "metadata": metadata,
        "input_warnings": warnings,
        "current_system_state": current_system_state,
        "top_alpha_samples": top_samples,
        "template_performance_summary": template_summary,
        "field_performance_summary": field_summary,
        "transform_window_summary": transform_summary,
        "failure_patterns": failure_patterns,
        "exploration_hypotheses": hypotheses,
        "avoid_list": avoid_list,
        "llm_task_brief_for_p8a": brief,
        "machine_readable_recommendations": machine,
        "assurance": {
            "llm_called": False,
            "api_called": False,
            "submit_alpha_called": False,
            "simulation_submit_called": False,
            "simulation_poll_called": False,
            "db_modified": False,
            "read_only_sidecar_inputs": True,
        },
    }


def write_template_lab_llm_context(
    context: Mapping[str, Any],
    *,
    out_json: str | Path = DEFAULT_OUT_JSON,
    out_md: str | Path = DEFAULT_OUT_MD,
) -> dict[str, str]:
    json_path = Path(out_json)
    md_path = Path(out_md)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(context, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(render_llm_context_markdown(context), encoding="utf-8")
    return {"json": str(json_path), "markdown": str(md_path)}


def render_llm_context_markdown(context: Mapping[str, Any]) -> str:
    metadata = context.get("metadata", {})
    state = context.get("current_system_state", {})
    machine = context.get("machine_readable_recommendations", {})
    lines = [
        "# Template Lab LLM Context",
        "",
        "## Executive Summary",
        "",
        f"- Generated: {metadata.get('generated_at', '')}",
        f"- Total candidates summarized: {metadata.get('total_candidates_observed', 0)}",
        f"- Simulation successes: {metadata.get('simulation_successes', 0)}",
        f"- Quality rejects: {metadata.get('quality_reject_count', 0)}",
        f"- Submit review: {metadata.get('submit_review_count', 0)}",
        f"- Unknown review: {metadata.get('unknown_review_count', 0)}",
        f"- Best Sharpe: {_fmt(metadata.get('best_sharpe'))}",
        f"- Best Fitness: {_fmt(metadata.get('best_fitness'))}",
        f"- Current chunk: {metadata.get('current_chunk', '')}",
        f"- Next phase: {machine.get('next_phase', 'P8A_LLM_ALPHA_MINING_BRAIN')}",
        "",
        "## Current State",
        "",
        f"- Stopped reason: {state.get('stopped_reason', '')}",
        f"- Safe to continue P6: {str(state.get('safe_to_continue_p6', False)).lower()}",
        f"- Missing metrics exist: {str(state.get('missing_metrics_exist', False)).lower()}",
        f"- Hygiene issues exist: {str(state.get('hygiene_issues_exist', False)).lower()}",
        f"- Next operational action: {state.get('next_operational_action', '')}",
        f"- Next command: `{metadata.get('recommended_next_command', '')}`",
        "",
        "## Best / Worst Samples",
        "",
    ]
    samples = context.get("top_alpha_samples", {})
    for name in ("top_by_sharpe", "top_by_fitness", "top_by_returns", "worst_by_sharpe"):
        lines.extend([f"### {name.replace('_', ' ').title()}", ""])
        lines.extend(_markdown_table(samples.get(name, []), SAMPLE_COLUMNS, limit=10))
        lines.append("")
    lines.extend(["## Template Insights", ""])
    lines.extend(
        _markdown_table(
            context.get("template_performance_summary", []),
            ["template_id", "samples", "max_sharpe", "max_fitness", "low_sharpe_rate", "LLM_context_label", "interpretation"],
            limit=30,
        )
    )
    lines.extend(["", "## Field Insights", ""])
    lines.extend(
        _markdown_table(
            context.get("field_performance_summary", []),
            ["name", "samples", "max_sharpe", "max_fitness", "suggested_action", "interpretation"],
            limit=30,
        )
    )
    lines.extend(["", "## Transform / Window Insights", ""])
    lines.extend(
        _markdown_table(
            context.get("transform_window_summary", []),
            ["kind", "name", "samples", "max_sharpe", "mean_fitness", "suggested_action"],
            limit=40,
        )
    )
    lines.extend(["", "## Failure Patterns", ""])
    lines.extend(
        _markdown_table(
            context.get("failure_patterns", []),
            ["pattern", "count", "affected_templates", "affected_fields", "example_queue_ids", "recommended_mitigation"],
            limit=20,
        )
    )
    lines.extend(["", "## Exploration Hypotheses", ""])
    for hypothesis in context.get("exploration_hypotheses", []):
        lines.extend(
            [
                f"- **{hypothesis.get('hypothesis_id')}** ({hypothesis.get('confidence')}): {hypothesis.get('rationale')}",
                f"  Evidence: {hypothesis.get('supporting_evidence')}",
            ]
        )
    lines.extend(["", "## Avoid List", ""])
    avoid = context.get("avoid_list", {})
    for key in ("templates_to_cool_down", "fields_to_cool_down", "transforms_to_reduce", "expression_families_to_avoid"):
        lines.append(f"- {key}: {', '.join(avoid.get(key, [])) or 'none'}")
    lines.extend(["", "## P8A Task Brief", ""])
    lines.append(context.get("llm_task_brief_for_p8a", ""))
    lines.extend(["", "## Next Recommended Command", "", f"`{metadata.get('recommended_next_command', '')}`"])
    return "\n".join(lines).rstrip() + "\n"


def _build_current_system_state(
    *,
    metadata: Mapping[str, Any],
    executive: Mapping[str, Any],
    current_run_state: Mapping[str, Any],
    hygiene: Mapping[str, Any],
    recommendation: Mapping[str, Any],
    auto_state: Mapping[str, Any],
    auto_summary_text: str,
) -> dict[str, Any]:
    submit_review = _int(metadata.get("submit_review_count"))
    unknown_review = _int(metadata.get("unknown_review_count"))
    missing_metrics = _int(executive.get("completed_missing_metrics_count")) > 0 or _int(
        hygiene.get("rows_with_alpha_id_but_missing_metrics")
    ) > 0
    hygiene_issues = missing_metrics or _int(hygiene.get("expression_only_collision_warnings")) > 0
    return {
        "current_chunk": _text(metadata.get("current_chunk")),
        "stopped_reason": _text(current_run_state.get("stopped_reason") or auto_state.get("stopped_reason")),
        "cycles_run": _int(current_run_state.get("cycles_run") or auto_state.get("cycles_run")),
        "submit_review_exists": submit_review > 0,
        "unknown_review_exists": unknown_review > 0,
        "safe_to_continue_p6": submit_review == 0 and unknown_review == 0,
        "missing_metrics_exist": missing_metrics,
        "hygiene_issues_exist": hygiene_issues,
        "next_operational_action": _text(recommendation.get("action")),
        "auto_loop_summary_available": bool(auto_summary_text),
    }


def _top_rows(rows: Sequence[Mapping[str, Any]], metric: str, limit: int, *, reverse: bool) -> list[dict[str, Any]]:
    candidates = [row for row in rows if _number(row.get(metric)) is not None]
    ordered = sorted(candidates, key=lambda row: _number(row.get(metric)) or -999.0, reverse=reverse)
    return [_project_sample(row) for row in ordered[:limit]]


def _project_sample(row: Mapping[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key in SAMPLE_COLUMNS:
        result[key] = _number(row.get(key)) if key in {"sharpe", "fitness", "returns", "turnover", "drawdown", "margin"} else _text(row.get(key))
    return result


def _build_template_summary(rows: Sequence[Mapping[str, Any]], *, min_evidence: int) -> list[dict[str, Any]]:
    summary = []
    for row in rows:
        samples = _int(row.get("evidence_count") or row.get("samples") or row.get("total_candidates_observed"))
        submit_review = _int(row.get("submit_review_count"))
        quality_reject = _int(row.get("quality_reject_count"))
        lifecycle = _int(row.get("lifecycle_neutral_count"))
        max_sharpe = _number(row.get("max_sharpe"))
        mean_sharpe = _number(row.get("mean_sharpe"))
        max_fitness = _number(row.get("max_fitness"))
        low_rate = _number(row.get("low_sharpe_rate"))
        label = _template_label(samples, min_evidence, submit_review, quality_reject, lifecycle, max_sharpe, max_fitness, low_rate)
        item = {
            "template_id": _text(row.get("template_id")),
            "samples": samples,
            "simulated_success_count": _int(row.get("simulated_success_count")),
            "quality_reject_count": quality_reject,
            "submit_review_count": submit_review,
            "lifecycle_neutral_count": lifecycle,
            "mean_sharpe": mean_sharpe,
            "max_sharpe": max_sharpe,
            "mean_fitness": _number(row.get("mean_fitness")),
            "max_fitness": max_fitness,
            "positive_sharpe_rate": _number(row.get("positive_sharpe_rate")),
            "positive_fitness_rate": _number(row.get("positive_fitness_rate")),
            "low_sharpe_rate": low_rate,
            "recommendation": _text(row.get("recommendation")),
            "LLM_context_label": label,
        }
        item["interpretation"] = _template_interpretation(item, min_evidence)
        summary.append(item)
    return summary


def _build_signal_summary(rows: Sequence[Mapping[str, Any]], *, min_evidence: int, kind: str) -> list[dict[str, Any]]:
    summary = []
    for row in rows:
        samples = _int(row.get("samples"))
        mean_sharpe = _number(row.get("mean_sharpe"))
        max_sharpe = _number(row.get("max_sharpe"))
        action = _signal_action(samples=samples, min_evidence=min_evidence, mean_sharpe=mean_sharpe, max_sharpe=max_sharpe)
        item = {
            "kind": kind,
            "name": _text(row.get("name")),
            "samples": samples,
            "mean_sharpe": mean_sharpe,
            "max_sharpe": max_sharpe,
            "mean_fitness": _number(row.get("mean_fitness")),
            "max_fitness": _number(row.get("max_fitness")),
            "best_queue_id": _text(row.get("best_queue_id")),
            "best_expression": _text(row.get("best_expression")),
            "quality_reject_count": _int(row.get("quality_reject_count")),
            "submit_review_count": _int(row.get("submit_review_count")),
            "suggested_action": action,
        }
        item["interpretation"] = _signal_interpretation(item, min_evidence)
        summary.append(item)
    return summary


def _build_transform_window_summary(rows: Sequence[Mapping[str, Any]], *, min_evidence: int) -> list[dict[str, Any]]:
    summary = []
    for row in rows:
        item = _build_signal_summary([row], min_evidence=min_evidence, kind=_text(row.get("kind")) or "transform")[0]
        summary.append(item)
    return summary


def _build_failure_patterns(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    patterns: dict[str, list[Mapping[str, Any]]] = {
        "low_sharpe": [row for row in rows if _text(row.get("quality_reason")) == "low_sharpe"],
        "negative_returns": [row for row in rows if (_number(row.get("returns")) or 0) < 0],
        "weak_fitness": [row for row in rows if _number(row.get("fitness")) is not None and (_number(row.get("fitness")) or 0) < 0.2],
        "high_drawdown": [row for row in rows if _number(row.get("drawdown")) is not None and (_number(row.get("drawdown")) or 0) > 0.5],
        "high_turnover": [row for row in rows if _number(row.get("turnover")) is not None and (_number(row.get("turnover")) or 0) > 0.7],
        "low_margin": [row for row in rows if _number(row.get("margin")) is not None and (_number(row.get("margin")) or 0) <= 0],
        "lifecycle_failures": [row for row in rows if _text(row.get("quality_decision")) == "retry_or_ignore" and "metric" not in _text(row.get("quality_reason"))],
        "missing_metrics": [row for row in rows if _text(row.get("alpha_id")) and not _has_metrics(row)],
        "pending_too_long": [row for row in rows if "pending" in _text(row.get("quality_reason"))],
    }
    output = []
    for pattern, group in patterns.items():
        if not group:
            continue
        output.append(
            {
                "pattern": pattern,
                "count": len(group),
                "affected_templates": _top_values(row.get("template_id") for row in group),
                "affected_fields": _top_values(_extract_field_names(row.get("expression")) for row in group),
                "example_queue_ids": [_text(row.get("queue_id")) for row in group[:5] if _text(row.get("queue_id"))],
                "recommended_mitigation": _mitigation(pattern),
            }
        )
    return output


def _build_hypotheses(
    templates: Sequence[Mapping[str, Any]],
    fields: Sequence[Mapping[str, Any]],
    transforms: Sequence[Mapping[str, Any]],
    top_samples: Mapping[str, Sequence[Mapping[str, Any]]],
    min_evidence: int,
) -> list[dict[str, Any]]:
    hypotheses: list[dict[str, Any]] = []
    promising_templates = [row for row in templates if row.get("LLM_context_label") in {"promising_but_insufficient", "needs_more_evidence"} and (_number(row.get("max_sharpe")) or -999) >= 0.4]
    if promising_templates:
        top = promising_templates[0]
        hypotheses.append(
            {
                "hypothesis_id": "H1_template_cautious_mutation",
                "rationale": f"{top.get('template_id')} has a relative best Sharpe of {_fmt(top.get('max_sharpe'))} but insufficient evidence.",
                "supporting_evidence": f"samples={top.get('samples')}, max_fitness={_fmt(top.get('max_fitness'))}, low_sharpe_rate={_fmt(top.get('low_sharpe_rate'))}",
                "suggested_template_ids": [row.get("template_id") for row in promising_templates[:3]],
                "suggested_fields": [row.get("name") for row in fields if row.get("suggested_action") in {"explore_more", "mutate_carefully"}][:5],
                "suggested_transforms": [row.get("name") for row in transforms if row.get("kind") == "transform" and row.get("suggested_action") in {"explore_more", "mutate_carefully"}][:5],
                "suggested_windows": [row.get("name").replace("window_", "") for row in transforms if row.get("kind") == "window" and row.get("suggested_action") in {"explore_more", "mutate_carefully"}][:5],
                "risk_flags": ["weak_evidence", "all_current_successes_quality_reject"],
                "confidence": "low" if _int(top.get("samples")) < min_evidence else "medium",
            }
        )
    weak_fields = [row for row in fields if row.get("suggested_action") == "cool_down"]
    if weak_fields:
        hypotheses.append(
            {
                "hypothesis_id": "H2_field_cooldown",
                "rationale": "Several fields show repeated low Sharpe or weak fitness and should be reduced until stronger evidence appears.",
                "supporting_evidence": "; ".join(f"{row.get('name')}: mean_sharpe={_fmt(row.get('mean_sharpe'))}" for row in weak_fields[:4]),
                "suggested_template_ids": [],
                "suggested_fields": [],
                "suggested_transforms": [],
                "suggested_windows": [],
                "risk_flags": ["field_concentration", "low_sharpe"],
                "confidence": "medium",
            }
        )
    best = top_samples.get("top_by_sharpe", [])
    if best:
        best_row = best[0]
        hypotheses.append(
            {
                "hypothesis_id": "H3_recombine_relative_best_structure",
                "rationale": f"Best observed alpha {best_row.get('queue_id')} reached Sharpe {_fmt(best_row.get('sharpe'))} but still failed quality.",
                "supporting_evidence": f"expression={best_row.get('expression')}",
                "suggested_template_ids": [_text(best_row.get("template_id"))],
                "suggested_fields": _extract_field_names(best_row.get("expression")),
                "suggested_transforms": _extract_transform_names(best_row.get("expression")),
                "suggested_windows": _extract_windows(best_row.get("expression")),
                "risk_flags": ["low_fitness_or_low_sharpe", "do_not_submit_directly"],
                "confidence": "low",
            }
        )
    return hypotheses


def _build_avoid_list(
    templates: Sequence[Mapping[str, Any]],
    fields: Sequence[Mapping[str, Any]],
    transforms: Sequence[Mapping[str, Any]],
    failures: Sequence[Mapping[str, Any]],
    min_evidence: int,
) -> dict[str, Any]:
    templates_cool = [
        _text(row.get("template_id"))
        for row in templates
        if _int(row.get("samples")) >= min_evidence and row.get("LLM_context_label") in {"weak_so_far", "avoid_for_now"}
    ]
    fields_cool = [_text(row.get("name")) for row in fields if row.get("suggested_action") == "cool_down" and _int(row.get("samples")) >= min_evidence]
    transforms_reduce = [
        _text(row.get("name"))
        for row in transforms
        if row.get("suggested_action") == "cool_down" and _int(row.get("samples")) >= min_evidence
    ]
    return {
        "templates_to_cool_down": templates_cool,
        "fields_to_cool_down": fields_cool,
        "transforms_to_reduce": transforms_reduce,
        "expression_families_to_avoid": _family_avoid_reasons(failures),
        "reasons": {
            "templates": "Cooled only when evidence_count reaches the configured threshold and outcomes remain weak.",
            "fields": "Reduced when enough samples show low mean Sharpe or repeated quality rejects.",
            "transforms": "Reduced when repeated samples are dominated by low Sharpe.",
        },
        "example_queue_ids": _top_values(queue for pattern in failures for queue in pattern.get("example_queue_ids", [])),
    }


def _build_machine_recommendations(
    *,
    current_system_state: Mapping[str, Any],
    template_summary: Sequence[Mapping[str, Any]],
    field_summary: Sequence[Mapping[str, Any]],
    transform_summary: Sequence[Mapping[str, Any]],
    global_rows: Sequence[Mapping[str, Any]],
    avoid_list: Mapping[str, Any],
) -> dict[str, Any]:
    submit_review = bool(current_system_state.get("submit_review_exists"))
    unknown_review = bool(current_system_state.get("unknown_review_exists"))
    fetch_ids = [
        _text(row.get("queue_id"))
        for row in global_rows
        if _text(row.get("alpha_id")) and not _has_metrics(row)
    ]
    return {
        "continue_p6": not submit_review and not unknown_review,
        "stop_reason": "submit_review" if submit_review else "unknown_review" if unknown_review else "",
        "fetch_missing_alpha_details_queue_ids": fetch_ids,
        "templates_promote": [row.get("template_id") for row in template_summary if row.get("LLM_context_label") == "submit_review_candidate"],
        "templates_keep_testing": [row.get("template_id") for row in template_summary if row.get("LLM_context_label") in {"promising_but_insufficient", "needs_more_evidence"}],
        "templates_cool_down": avoid_list.get("templates_to_cool_down", []),
        "fields_explore_more": [row.get("name") for row in field_summary if row.get("suggested_action") == "explore_more"],
        "fields_cool_down": avoid_list.get("fields_to_cool_down", []),
        "transforms_explore_more": [row.get("name") for row in transform_summary if row.get("suggested_action") == "explore_more"],
        "transforms_reduce": avoid_list.get("transforms_to_reduce", []),
        "next_phase": "P8A_LLM_ALPHA_MINING_BRAIN",
    }


def _build_llm_task_brief(
    metadata: Mapping[str, Any],
    state: Mapping[str, Any],
    hypotheses: Sequence[Mapping[str, Any]],
    avoid_list: Mapping[str, Any],
) -> str:
    hypothesis_ids = ", ".join(_text(row.get("hypothesis_id")) for row in hypotheses) or "none"
    return (
        "P8A should propose a small set of Template Lab candidate templates or mutations using only the evidence in this "
        "context. Optimize for Sharpe, fitness, returns, drawdown control, turnover sanity, margin, long/short balance, "
        "economic interpretability, and diversity. Avoid direct resubmission of weak expressions, avoid over-promoting "
        "one-sample winners, and reduce items listed in the cooldown lists. Current evidence is weak: "
        f"best_sharpe={_fmt(metadata.get('best_sharpe'))}, best_fitness={_fmt(metadata.get('best_fitness'))}, "
        f"submit_review_exists={state.get('submit_review_exists')}. Test hypotheses: {hypothesis_ids}. "
        "P8A output should be machine-readable JSON containing proposed_template_mutations, rationale, expected_risk, "
        "dedup_keys_to_avoid, and validation_notes. Safety constraints: the LLM must not submit alpha, call APIs, poll "
        "simulations, access credentials, or write databases; it only proposes candidates for later validation and simulation."
    )


def _template_label(
    samples: int,
    min_evidence: int,
    submit_review: int,
    quality_reject: int,
    lifecycle: int,
    max_sharpe: float | None,
    max_fitness: float | None,
    low_rate: float | None,
) -> str:
    if submit_review > 0:
        return "submit_review_candidate"
    if samples == 0 and lifecycle > 0:
        return "lifecycle_only"
    if samples < min_evidence:
        if (max_sharpe or -999) >= 0.4 or (max_fitness or -999) >= 0.15:
            return "promising_but_insufficient"
        return "needs_more_evidence"
    if low_rate is not None and low_rate >= 0.8 and quality_reject >= samples:
        return "avoid_for_now"
    if (max_sharpe or -999) < 0.2:
        return "weak_so_far"
    return "needs_more_evidence"


def _template_interpretation(row: Mapping[str, Any], min_evidence: int) -> str:
    label = _text(row.get("LLM_context_label"))
    template_id = _text(row.get("template_id"))
    samples = _int(row.get("samples"))
    if label == "promising_but_insufficient":
        return f"{template_id} has a relative bright spot but only {samples}/{min_evidence} evidence samples; mutate cautiously."
    if label == "avoid_for_now":
        return f"{template_id} has enough weak evidence and repeated low_sharpe outcomes; cool down for now."
    if label == "weak_so_far":
        return f"{template_id} has enough evidence with weak aggregate metrics; reduce allocation."
    if label == "lifecycle_only":
        return f"{template_id} has lifecycle-only evidence; do not judge alpha quality yet."
    if label == "submit_review_candidate":
        return f"{template_id} has an official submit_review candidate; stop for manual inspection."
    return f"{template_id} needs more evidence before promotion or retirement."


def _signal_action(*, samples: int, min_evidence: int, mean_sharpe: float | None, max_sharpe: float | None) -> str:
    if samples < min_evidence:
        return "mutate_carefully" if (max_sharpe or -999) >= 0.4 else "insufficient_evidence"
    if mean_sharpe is not None and mean_sharpe >= 0.35:
        return "explore_more"
    if mean_sharpe is not None and mean_sharpe < 0.2:
        return "cool_down"
    return "mutate_carefully"


def _signal_interpretation(row: Mapping[str, Any], min_evidence: int) -> str:
    name = _text(row.get("name"))
    samples = _int(row.get("samples"))
    action = _text(row.get("suggested_action"))
    if action == "explore_more":
        return f"{name} has enough relative evidence with better-than-baseline mean Sharpe; explore controlled variants."
    if action == "mutate_carefully":
        return f"{name} has a useful best sample but evidence remains thin; mutate with small changes."
    if action == "cool_down":
        return f"{name} has {samples} samples with weak mean Sharpe; reduce near-term use."
    return f"{name} has fewer than {min_evidence} usable samples; do not over-interpret."


def _mitigation(pattern: str) -> str:
    return {
        "low_sharpe": "Reduce repeated families and test only small, economically motivated mutations.",
        "negative_returns": "Check directionality and avoid blind inverse promotion until stronger validation exists.",
        "weak_fitness": "Prefer simpler signals with smoother returns and stronger risk-adjusted profile.",
        "high_drawdown": "Test longer smoothing windows or safer neutralization variants.",
        "high_turnover": "Increase smoothing or reduce short-window delta/rank variants.",
        "low_margin": "Prefer signals with cleaner return per turnover evidence.",
        "lifecycle_failures": "Keep lifecycle-neutral; retry only through explicit operations.",
        "missing_metrics": "Run fetch-missing-alpha-details before using these as evidence.",
        "pending_too_long": "Continue P6 polling or inspect stale progress URLs.",
    }.get(pattern, "Review before allocating more candidates.")


def _family_avoid_reasons(failures: Sequence[Mapping[str, Any]]) -> list[str]:
    reasons = []
    for pattern in failures:
        if pattern.get("pattern") in {"high_turnover", "high_drawdown", "low_sharpe"} and _int(pattern.get("count")) >= 3:
            reasons.append(_text(pattern.get("pattern")))
    return reasons


def _extract_field_names(expression: Any) -> list[str]:
    text = _text(expression)
    names = []
    operators = set(_extract_transform_names(text)) | KNOWN_OPERATORS | {"nan", "true", "false"}
    for token in __import__("re").findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", text):
        lower = token.lower()
        if lower not in operators and lower not in names:
            names.append(lower)
    return names


def _extract_transform_names(expression: Any) -> list[str]:
    text = _text(expression)
    names = []
    for token in __import__("re").findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", text):
        lower = token.lower()
        if lower not in names:
            names.append(lower)
    return names


def _extract_windows(expression: Any) -> list[str]:
    text = _text(expression)
    values = []
    for token in __import__("re").findall(r"(?<![A-Za-z_])\b\d+\b", text):
        if token not in values:
            values.append(token)
    return values


def _top_values(values: Iterable[Any]) -> list[str]:
    flattened: list[str] = []
    for value in values:
        if isinstance(value, list):
            flattened.extend(_text(item) for item in value if _text(item))
        elif _text(value):
            flattened.append(_text(value))
    counts = Counter(flattened)
    return [value for value, _ in counts.most_common(5)]


def _has_metrics(row: Mapping[str, Any]) -> bool:
    return all(_number(row.get(key)) is not None for key in ("sharpe", "fitness", "returns", "turnover", "drawdown"))


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    return value if isinstance(value, dict) else {}


def _load_csv(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def _read_text(path: Path) -> str:
    if not path.exists():
        return ""
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return ""


def _input_warnings(paths: Sequence[Path]) -> list[str]:
    return [f"missing_optional_file:{path}" for path in paths if not path.exists()]


def _markdown_table(rows: Sequence[Mapping[str, Any]], columns: Sequence[str], *, limit: int) -> list[str]:
    if not rows:
        return ["No rows."]
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in rows[:limit]:
        lines.append("| " + " | ".join(_md(row.get(column)) for column in columns) + " |")
    if len(rows) > limit:
        lines.append(f"Showing {limit} of {len(rows)} rows.")
    return lines


def _md(value: Any) -> str:
    return _fmt(value).replace("|", "\\|").replace("\n", " ")[:180]


def _fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, list):
        return ", ".join(_text(item) for item in value)
    return str(value)


def _text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.lower() in {"none", "null", "nan"} else text


def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = _text(value)
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _int(value: Any) -> int:
    number = _number(value)
    return int(number) if number is not None else 0
