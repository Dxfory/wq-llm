"""Discovery v1 raw candidate generation for Alpha Factory."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any

from generation_two.alpha_factory.common import (
    DISCOVERY_SUMMARY_PATH,
    RAW_CANDIDATE_POOL_PATH,
    normalize_expression,
    stable_hash,
    write_jsonl,
)
from generation_two.alpha_factory.discovery.diversity_filter import filter_candidates
from generation_two.alpha_factory.discovery.field_sampler import load_field_choices
from generation_two.alpha_factory.discovery.template_sampler import iter_expression_specs, iter_settings


def generate_discovery_candidates(max_candidates: int = 500, seed: int | None = None) -> dict[str, Any]:
    generated_at = _generated_at(seed)
    fields, field_exclusions = load_field_choices()
    candidates: list[dict[str, Any]] = []
    for field_choice in fields:
        for expression_spec in iter_expression_specs(field_choice.field):
            for settings in iter_settings():
                candidate = _candidate_from_spec(field_choice.field, field_choice.field_family, expression_spec, settings, generated_at)
                candidates.append(candidate)

    selected, filter_stats = filter_candidates(candidates, max_candidates=max_candidates, seed=seed)
    for index, candidate in enumerate(selected, start=1):
        candidate["candidate_rank"] = index

    written = write_jsonl(RAW_CANDIDATE_POOL_PATH, selected)
    summary = _build_summary(generated_at, max_candidates, written, field_exclusions, filter_stats, selected)
    _write_summary_markdown(summary, selected)
    return summary


def _candidate_from_spec(
    field: str,
    field_family: str,
    expression_spec: dict[str, object],
    settings: dict[str, object],
    generated_at: str,
) -> dict[str, Any]:
    expression = str(expression_spec["expression"])
    settings_copy = dict(settings)
    unique_basis = f"discovery_v1|{expression}|{settings_copy}"
    return {
        "candidate_id": stable_hash(unique_basis, "disc_"),
        "created_at": generated_at,
        "source": "discovery_v1",
        "field": field,
        "field_family": field_family,
        "expression": expression,
        "expression_family": str(expression_spec["expression_family"]),
        "parameter_signature": str(expression_spec["parameter_signature"]),
        "parameters": dict(expression_spec.get("parameters") or {}),
        "template_intent": str(expression_spec.get("template_intent") or ""),
        "settings": settings_copy,
        "status": "pending_simulation",
        "auto_submit_allowed": False,
        "submit_ready": False,
    }


def _build_summary(
    generated_at: str,
    max_candidates: int,
    written: int,
    field_exclusions: dict[str, int],
    filter_stats: dict[str, Any],
    selected: list[dict[str, Any]],
) -> dict[str, Any]:
    decay_distribution = Counter(str(item["settings"]["decay"]) for item in selected)
    truncation_distribution = Counter(str(item["settings"]["truncation"]) for item in selected)
    expression_family_distribution = Counter(str(item["expression_family"]) for item in selected)
    n_distribution = Counter(_parameter_bucket(item, "N") for item in selected)
    m_distribution = Counter(_parameter_bucket(item, "M") for item in selected)
    top_50 = selected[:50]
    top_50_n_distribution = Counter(_parameter_bucket(item, "N") for item in top_50)
    top_50_m_distribution = Counter(_parameter_bucket(item, "M") for item in top_50)
    near_manual_promising_structure_count = sum(1 for item in selected if _near_manual_promising_structure(item))
    top_50_near_manual_promising_structure_count = sum(1 for item in top_50 if _near_manual_promising_structure(item))
    blacklist_exclusions = Counter(filter_stats.get("blacklist_exclusions") or {})
    for reason, count in field_exclusions.items():
        if count:
            blacklist_exclusions[f"field_sampler:{reason}"] += count
    return {
        "generated_at": generated_at,
        "source": "discovery_v1",
        "max_candidates": max_candidates,
        "candidate_count": written,
        "input_candidates": filter_stats.get("input_candidates", 0),
        "valid_before_diversity": filter_stats.get("valid_before_diversity", 0),
        "field_exclusions": field_exclusions,
        "blacklist_exclusions": dict(sorted(blacklist_exclusions.items())),
        "expression_family_distribution": dict(sorted(expression_family_distribution.items())),
        "template_intent_distribution": filter_stats.get("template_intent_distribution", {}),
        "n_distribution": dict(sorted(n_distribution.items(), key=_parameter_sort_key)),
        "m_distribution": dict(sorted(m_distribution.items(), key=_parameter_sort_key)),
        "top_50_n_distribution": dict(sorted(top_50_n_distribution.items(), key=_parameter_sort_key)),
        "top_50_m_distribution": dict(sorted(top_50_m_distribution.items(), key=_parameter_sort_key)),
        "near_manual_promising_structure_count": near_manual_promising_structure_count,
        "top_50_near_manual_promising_structure_count": top_50_near_manual_promising_structure_count,
        "decay_distribution": dict(sorted(decay_distribution.items(), key=lambda item: int(item[0]))),
        "truncation_distribution": dict(sorted(truncation_distribution.items(), key=lambda item: float(item[0]))),
        "auto_submit_allowed": False,
        "submit_ready": False,
        "api_calls": 0,
        "db_writes": 0,
    }


def _write_summary_markdown(summary: dict[str, Any], candidates: list[dict[str, Any]]) -> None:
    lines = [
        "# Discovery Summary",
        "",
        f"- Generated at: {summary['generated_at']}",
        f"- Source: {summary['source']}",
        f"- Candidates written: {summary['candidate_count']}",
        f"- Input candidate/settings pairs: {summary['input_candidates']}",
        f"- Valid before diversity: {summary['valid_before_diversity']}",
        "- Auto submit allowed: false",
        "- Submit ready: false",
        "- API calls: 0",
        "- DB writes: 0",
        "",
        "## Expression Family Distribution",
    ]
    lines.extend(_dict_lines(summary["expression_family_distribution"]))
    lines.extend(["", "## N Distribution"])
    lines.extend(_dict_lines(summary["n_distribution"]))
    lines.extend(["", "## M Distribution"])
    lines.extend(_dict_lines(summary["m_distribution"]))
    lines.extend(["", "## Top 50 N Distribution"])
    lines.extend(_dict_lines(summary["top_50_n_distribution"]))
    lines.extend(["", "## Top 50 M Distribution"])
    lines.extend(_dict_lines(summary["top_50_m_distribution"]))
    lines.extend(
        [
            "",
            "## Manual Promising Structure",
            f"- total_near_manual_promising_structure: {summary['near_manual_promising_structure_count']}",
            f"- top_50_near_manual_promising_structure: {summary['top_50_near_manual_promising_structure_count']}",
        ]
    )
    lines.extend(["", "## Decay Distribution"])
    lines.extend(_dict_lines(summary["decay_distribution"]))
    lines.extend(["", "## Truncation Distribution"])
    lines.extend(_dict_lines(summary["truncation_distribution"]))
    lines.extend(["", "## Blacklist Exclusions"])
    lines.extend(_dict_lines(summary["blacklist_exclusions"]))
    lines.extend(["", "## First 10 Candidates"])
    for candidate in candidates[:10]:
        settings = candidate["settings"]
        lines.append(
            "- "
            f"{candidate['candidate_id']}: {candidate['expression']} "
            f"[decay={settings['decay']}, truncation={settings['truncation']}]"
        )
    if not candidates:
        lines.append("- none")
    DISCOVERY_SUMMARY_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _dict_lines(values: dict[str, Any]) -> list[str]:
    if not values:
        return ["- none"]
    return [f"- {key}: {value}" for key, value in values.items()]


def _parameter_bucket(candidate: dict[str, Any], name: str) -> str:
    params = candidate.get("parameters")
    if not isinstance(params, dict) or name not in params:
        return f"{name}=none"
    return f"{name}={params.get(name)}"


def _parameter_sort_key(item: tuple[str, Any]) -> tuple[int, object]:
    key = item[0]
    if "=" not in key:
        return (1, key)
    _, value = key.split("=", 1)
    if value == "none":
        return (1, value)
    try:
        return (0, int(value))
    except ValueError:
        return (1, value)


def _near_manual_promising_structure(candidate: dict[str, Any]) -> bool:
    params = candidate.get("parameters")
    if not isinstance(params, dict):
        params = {}
    try:
        n_value = int(params.get("N") or 0)
    except (TypeError, ValueError):
        n_value = 0
    expression = normalize_expression(str(candidate.get("expression") or ""))
    return (
        str(candidate.get("field") or "") == "anl10_cpsnormal_increase_fy1"
        and n_value in {40, 50, 60}
        and "ts_zscore" in expression
        and "rank(" in expression
    )


def _generated_at(seed: int | None) -> str:
    if seed is None:
        return datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    return (datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=seed)).isoformat()
