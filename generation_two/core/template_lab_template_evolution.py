"""P8B result-aware Template Lab template evolution sidecar.

This module converts P8A recommendations into evolved seed-pool and candidate
artifacts. It is intentionally sidecar-only: no LLM calls, no WorldQuant API
calls, no simulation submit/poll calls, no Submit Alpha, no DB writes, and no
GUI/Step4/Step5/Step6 or alpha_factory runtime changes.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


DEFAULT_RECOMMENDATIONS = Path("generation_two/memory/template_lab_llm_recommendations.json")
DEFAULT_LLM_CONTEXT = Path("generation_two/memory/template_lab_llm_context.json")
DEFAULT_DASHBOARD_JSON = Path("generation_two/memory/template_lab_mining_dashboard.json")
DEFAULT_GLOBAL_RESULTS = Path("generation_two/memory/template_lab_global_results.csv")
DEFAULT_TEMPLATE_LEADERBOARD = Path("generation_two/memory/template_lab_template_leaderboard.csv")
DEFAULT_FIELD_LEADERBOARD = Path("generation_two/memory/template_lab_field_leaderboard.csv")
DEFAULT_TRANSFORM_LEADERBOARD = Path("generation_two/memory/template_lab_transform_leaderboard.csv")
DEFAULT_SEED_POOL = Path("generation_two/config/template_seed_pool.jsonl")
DEFAULT_BALANCED_QUEUE = Path("generation_two/memory/template_lab_balanced_queue.jsonl")
DEFAULT_OUT_SEED_POOL = Path("generation_two/memory/template_seed_pool_evolved.jsonl")
DEFAULT_OUT_CANDIDATES = Path("generation_two/memory/template_lab_evolved_candidates.jsonl")
DEFAULT_OUT_STATE = Path("generation_two/memory/template_lab_evolution_state.json")
DEFAULT_OUT_REPORT = Path("generation_two/reports/template_lab_template_evolution_report.md")

SAFE_OPERATORS = {"rank", "ts_mean", "ts_delta", "ts_zscore", "ts_rank", "ts_min", "ts_max", "decay_linear"}
UNSAFE_EXPRESSION_PATTERNS = (
    ";",
    "import",
    "exec",
    "eval",
    "open(",
    "os.",
    "subprocess",
    "requests",
    "http",
    "credential",
    "token",
    "cookie",
    "submit alpha",
    "worldquant api",
)
UNSAFE_TEXT_PATTERNS = (
    "submit alpha",
    "worldquant api",
    "api call",
    "call api",
    "submit simulation",
    "poll simulation",
    "credential",
    "credentials",
    "bypass quality",
    "bypass quality gate",
    "skip dedup",
    "skip risk",
    "modify step4",
    "modify step5",
    "modify step6",
)
WINDOW_MUTATIONS = {
    "5": ["10", "20"],
    "10": ["5", "20", "60"],
    "20": ["10", "60"],
    "60": ["20"],
}
TRANSFORM_MUTATIONS = {
    "ts_mean": ["ts_delta"],
    "ts_delta": ["ts_mean"],
    "ts_zscore": ["ts_rank"],
    "ts_rank": ["ts_zscore"],
    "ts_min": ["ts_max"],
    "ts_max": ["ts_min"],
}


class TemplateEvolutionError(ValueError):
    """Raised when P8B cannot safely evolve templates from inputs."""


def build_template_lab_evolution(
    *,
    recommendations: str | Path = DEFAULT_RECOMMENDATIONS,
    llm_context: str | Path = DEFAULT_LLM_CONTEXT,
    dashboard_json: str | Path = DEFAULT_DASHBOARD_JSON,
    global_results: str | Path = DEFAULT_GLOBAL_RESULTS,
    template_leaderboard: str | Path = DEFAULT_TEMPLATE_LEADERBOARD,
    field_leaderboard: str | Path = DEFAULT_FIELD_LEADERBOARD,
    transform_leaderboard: str | Path = DEFAULT_TRANSFORM_LEADERBOARD,
    seed_pool: str | Path = DEFAULT_SEED_POOL,
    balanced_queue: str | Path = DEFAULT_BALANCED_QUEUE,
    min_evidence: int = 3,
    max_candidates: int = 200,
    generated_at: str | None = None,
) -> dict[str, Any]:
    generated_at = generated_at or _now()
    paths = {
        "recommendations": str(recommendations),
        "llm_context": str(llm_context),
        "dashboard_json": str(dashboard_json),
        "global_results": str(global_results),
        "template_leaderboard": str(template_leaderboard),
        "field_leaderboard": str(field_leaderboard),
        "transform_leaderboard": str(transform_leaderboard),
        "seed_pool": str(seed_pool),
        "balanced_queue": str(balanced_queue),
    }
    rec = _load_json(Path(recommendations))
    context = _load_json(Path(llm_context))
    dashboard = _load_json(Path(dashboard_json))
    seeds = _load_jsonl(Path(seed_pool))
    global_rows = _load_csv(Path(global_results))
    template_rows = _load_csv(Path(template_leaderboard))
    field_rows = _load_csv(Path(field_leaderboard))
    transform_rows = _load_csv(Path(transform_leaderboard))
    balanced_rows = _load_jsonl(Path(balanced_queue))

    safety_violations = validate_recommendations_for_evolution(rec)
    if safety_violations:
        state = _state(
            generated_at=generated_at,
            recommendation_source=_recommendation_source(rec),
            paths=paths,
            templates_loaded=len(seeds),
            template_actions_processed=0,
            candidate_ideas_processed=0,
            evolved_templates_written=0,
            evolved_candidates_written=0,
            blocked_candidates=0,
            safety_violations=safety_violations,
            min_evidence=min_evidence,
        )
        return {
            "state": state,
            "evolved_seed_pool": [],
            "evolved_candidates": [],
            "blocked_candidates": [],
            "report": render_evolution_report(state, [], [], []),
        }

    template_evidence = _template_evidence_index(template_rows, context)
    action_index = {_text(row.get("template_id")): row for row in _list(rec.get("template_actions")) if _text(row.get("template_id"))}
    recommendation_source = _recommendation_source(rec)
    field_actions = _field_actions(rec)
    field_evidence = _signal_evidence_index(field_rows)
    transform_evidence = _signal_evidence_index(transform_rows)
    fields_explore = [field for field, row in field_actions.items() if row.get("action") in {"explore_more", "mutate_carefully"}]
    fields_cooldown = [field for field, row in field_actions.items() if row.get("action") in {"cool_down", "avoid_for_now"}]
    known_expressions = _known_expression_set(global_rows, balanced_rows)
    evolved_seed_pool = [
        _evolve_seed_row(seed, action_index.get(_text(seed.get("template_id")), {}), template_evidence, recommendation_source, min_evidence)
        for seed in seeds
    ]
    idea_candidates, blocked = _candidates_from_ideas(
        rec,
        known_expressions=known_expressions,
        fields_explore=fields_explore,
        fields_cooldown=fields_cooldown,
        field_evidence=field_evidence,
        transform_evidence=transform_evidence,
        recommendation_source=recommendation_source,
        max_candidates=max_candidates,
        min_evidence=min_evidence,
    )
    state = _state(
        generated_at=generated_at,
        recommendation_source=recommendation_source,
        paths=paths,
        templates_loaded=len(seeds),
        template_actions_processed=len(action_index),
        candidate_ideas_processed=len(_list(rec.get("candidate_template_ideas"))),
        evolved_templates_written=len(evolved_seed_pool),
        evolved_candidates_written=len(idea_candidates),
        blocked_candidates=len(blocked),
        safety_violations=[],
        min_evidence=min_evidence,
    )
    return {
        "state": state,
        "evolved_seed_pool": evolved_seed_pool,
        "evolved_candidates": idea_candidates,
        "blocked_candidates": blocked,
        "report": render_evolution_report(state, evolved_seed_pool, idea_candidates, blocked),
        "dashboard_digest": _dashboard_digest(dashboard),
    }


def write_template_lab_evolution_outputs(
    result: Mapping[str, Any],
    *,
    out_seed_pool: str | Path = DEFAULT_OUT_SEED_POOL,
    out_candidates: str | Path = DEFAULT_OUT_CANDIDATES,
    out_state: str | Path = DEFAULT_OUT_STATE,
    out_report: str | Path = DEFAULT_OUT_REPORT,
) -> dict[str, str]:
    seed_path = Path(out_seed_pool)
    candidate_path = Path(out_candidates)
    state_path = Path(out_state)
    report_path = Path(out_report)
    for path in (seed_path, candidate_path, state_path, report_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    _write_jsonl(seed_path, result.get("evolved_seed_pool", []))
    _write_jsonl(candidate_path, result.get("evolved_candidates", []))
    state_path.write_text(json.dumps(result.get("state", {}), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report_path.write_text(_text(result.get("report")), encoding="utf-8")
    return {
        "evolved_seed_pool": str(seed_path),
        "evolved_candidates": str(candidate_path),
        "state": str(state_path),
        "report": str(report_path),
    }


def validate_recommendations_for_evolution(recommendations: Mapping[str, Any]) -> list[str]:
    violations: list[str] = []
    safety = _mapping(recommendations.get("safety"))
    if safety.get("submit_alpha") is True:
        violations.append("safety.submit_alpha_true")
    if safety.get("worldquant_api_call") is True:
        violations.append("safety.worldquant_api_call_true")
    if safety.get("db_write") is True:
        violations.append("safety.db_write_true")
    for location, value in _iter_recommendation_text(recommendations):
        lower = value.lower()
        for pattern in UNSAFE_TEXT_PATTERNS:
            if pattern in lower:
                violations.append(f"unsafe_instruction:{location}:{pattern}")
    for idea in _list(recommendations.get("candidate_template_ideas")):
        expression = _text(_mapping(idea).get("proposed_expression_pattern"))
        ok, reason = is_safe_expression(expression)
        if not ok:
            violations.append(f"unsafe_candidate_expression:{_text(_mapping(idea).get('idea_id'))}:{reason}")
    return violations


def is_safe_expression(expression: str) -> tuple[bool, str]:
    text = _text(expression)
    lower = text.lower()
    if not text:
        return False, "empty_expression"
    for marker in UNSAFE_EXPRESSION_PATTERNS:
        if marker in lower:
            return False, f"unsafe_marker:{marker}"
    operators = re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", text)
    unsafe_ops = [operator for operator in operators if operator not in SAFE_OPERATORS]
    if unsafe_ops:
        return False, f"unsafe_operator:{','.join(sorted(set(unsafe_ops)))}"
    if text.count("(") != text.count(")"):
        return False, "unbalanced_parentheses"
    return True, ""


def mutate_windows(windows: Sequence[Any]) -> list[str]:
    mutated: list[str] = []
    for window in windows:
        key = _text(window)
        for value in WINDOW_MUTATIONS.get(key, []):
            if value not in mutated:
                mutated.append(value)
    return mutated


def mutate_transforms(transforms: Sequence[Any]) -> list[str]:
    mutated: list[str] = []
    for transform in transforms:
        key = _text(transform)
        for value in TRANSFORM_MUTATIONS.get(key, []):
            if value not in mutated:
                mutated.append(value)
    return mutated


def render_evolution_report(
    state: Mapping[str, Any],
    evolved_seed_pool: Sequence[Mapping[str, Any]],
    evolved_candidates: Sequence[Mapping[str, Any]],
    blocked_candidates: Sequence[Mapping[str, Any]],
) -> str:
    action_counts = Counter(_text(row.get("evolution_action")) for row in evolved_seed_pool)
    lines = [
        "# Template Lab Template Evolution Report",
        "",
        "## Executive Summary",
        "",
        f"- Generated: {state.get('generated_at', '')}",
        f"- Recommendation source: {state.get('recommendation_source', '')}",
        f"- Templates loaded: {state.get('templates_loaded', 0)}",
        f"- Template actions processed: {state.get('template_actions_processed', 0)}",
        f"- Evolved templates written: {state.get('evolved_templates_written', 0)}",
        f"- Evolved candidates written: {state.get('evolved_candidates_written', 0)}",
        f"- Blocked candidates: {state.get('blocked_candidates', 0)}",
        f"- Safety violations: {', '.join(state.get('safety_violations', [])) or 'none'}",
        "",
        "## Template Action Summary",
        "",
    ]
    for action, count in sorted(action_counts.items()):
        lines.append(f"- {action or 'none'}: {count}")
    lines.extend(["", "## Promoted / Kept / Cooled / Retired Templates", ""])
    lines.extend(
        _table(
            evolved_seed_pool,
            ["template_id", "status", "evolution_action", "confidence", "weight_before", "weight_after", "weight_change_reason"],
            50,
        )
    )
    lines.extend(["", "## New Candidate Ideas", ""])
    lines.extend(
        _table(
            evolved_candidates,
            ["candidate_id", "parent_template_id", "idea_id", "expression", "confidence", "safe_to_simulate", "risk_flags"],
            50,
        )
    )
    lines.extend(["", "## Blocked Unsafe / Invalid Candidates", ""])
    lines.extend(_table(blocked_candidates, ["idea_id", "expression", "blocked_reason"], 50))
    lines.extend(
        [
            "",
            "## Risk Flags",
            "",
            f"- Candidate risk flags: {', '.join(_top_values(flag for row in evolved_candidates for flag in _list(row.get('risk_flags')))) or 'none'}",
            "",
            "## Top Evolved Candidates",
            "",
        ]
    )
    lines.extend(_table(sorted(evolved_candidates, key=lambda row: _number(row.get("priority")) or 999)[:20], ["candidate_id", "expression", "priority", "rationale"], 20))
    lines.extend(
        [
            "",
            "## Safety Checklist",
            "",
            "- LLM called: false",
            "- API called: false",
            "- WorldQuant API called: false",
            "- Submit Alpha called: false",
            "- DB modified: false",
            "- GUI/Step4/Step5/Step6 modified: false",
            "- alpha_factory runtime modified: false",
            "",
            "## Next Phase",
            "",
            "P10 Factor Family Dedup / Similarity / Overfit Control",
        ]
    )
    return "\n".join(lines).rstrip() + "\n"


def _evolve_seed_row(
    seed: Mapping[str, Any],
    action: Mapping[str, Any],
    evidence_index: Mapping[str, Mapping[str, Any]],
    recommendation_source: str,
    min_evidence: int,
) -> dict[str, Any]:
    template_id = _text(seed.get("template_id"))
    evidence = _mapping(evidence_index.get(template_id))
    requested_action = _text(action.get("action")) or _text(seed.get("status")) or "keep_testing"
    confidence = _cap_confidence(_text(action.get("confidence")) or "low", recommendation_source)
    weight_before = _number(seed.get("base_weight")) or _number(seed.get("weight")) or 1.0
    evidence_count = int(_number(evidence.get("evidence_count") or evidence.get("samples")) or _number(_mapping(action.get("evidence")).get("sample_count")) or 0)
    quality_reject_count = int(_number(evidence.get("quality_reject_count") or _mapping(action.get("evidence")).get("quality_reject_count")) or 0)
    status, weight_after, reason = _weight_after(
        requested_action=requested_action,
        confidence=confidence,
        weight_before=weight_before,
        evidence_count=evidence_count,
        quality_reject_count=quality_reject_count,
        min_evidence=min_evidence,
        recommendation_source=recommendation_source,
    )
    row = dict(seed)
    row.update(
        {
            "parent_template_id": template_id,
            "source": "p8a_recommendation" if action else "original",
            "status": status,
            "evolution_action": requested_action if action else "unchanged",
            "evolution_reason": _text(action.get("reason")) if action else "No P8A action; preserved original template.",
            "confidence": confidence,
            "weight_before": round(weight_before, 6),
            "weight_after": round(weight_after, 6),
            "weight": round(weight_after, 6),
            "base_expression_pattern": _text(seed.get("template_expression") or seed.get("expression_template")),
            "allowed_fields": [],
            "allowed_transforms": list(seed.get("operator_family") or []),
            "allowed_windows": _list(seed.get("default_lookbacks")),
            "risk_flags": _risk_flags_for_seed(requested_action, evidence_count, quality_reject_count),
            "evidence_summary": {
                "evidence_count": evidence_count,
                "quality_reject_count": quality_reject_count,
                "max_sharpe": _number(evidence.get("max_sharpe")),
                "max_fitness": _number(evidence.get("max_fitness")),
                "low_sharpe_rate": _number(evidence.get("low_sharpe_rate")),
            },
            "weight_change_reason": reason,
            "created_by": "P8B",
        }
    )
    return row


def _weight_after(
    *,
    requested_action: str,
    confidence: str,
    weight_before: float,
    evidence_count: int,
    quality_reject_count: int,
    min_evidence: int,
    recommendation_source: str,
) -> tuple[str, float, str]:
    factor = 1.0
    status = "active"
    reason = "preserved"
    if requested_action == "promote":
        if evidence_count >= min_evidence and recommendation_source != "rule_based_fallback":
            factor = 1.15
            reason = "promotion_with_sufficient_evidence"
        else:
            factor = 1.03
            reason = "promotion_capped_due_to_low_evidence_or_fallback"
    elif requested_action in {"keep_testing", "mutate"}:
        factor = 1.02 if requested_action == "mutate" else 1.0
        reason = "kept_for_more_evidence" if requested_action == "keep_testing" else "modest_mutation_weight"
    elif requested_action == "cool_down":
        factor = 0.65 if evidence_count >= min_evidence else 0.85
        status = "cooldown"
        reason = "cool_down_repeated_weak_evidence" if evidence_count >= min_evidence else "cool_down_capped_low_evidence"
    elif requested_action == "retire_candidate":
        if evidence_count >= min_evidence and quality_reject_count >= min_evidence:
            factor = 0.30
            status = "retired"
            reason = "retired_after_sufficient_repeated_rejects"
        else:
            factor = 0.75
            status = "cooldown"
            reason = "retirement_blocked_by_insufficient_evidence"
    if confidence == "low":
        factor = 1.0 + (factor - 1.0) * 0.5
    return status, max(0.0, weight_before * factor), reason


def _candidates_from_ideas(
    recommendations: Mapping[str, Any],
    *,
    known_expressions: set[str],
    fields_explore: Sequence[str],
    fields_cooldown: Sequence[str],
    field_evidence: Mapping[str, Mapping[str, Any]],
    transform_evidence: Mapping[str, Mapping[str, Any]],
    recommendation_source: str,
    max_candidates: int,
    min_evidence: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    candidates: list[dict[str, Any]] = []
    blocked: list[dict[str, Any]] = []
    seen = set(known_expressions)
    for idea in _list(recommendations.get("candidate_template_ideas")):
        idea_map = _mapping(idea)
        idea_id = _text(idea_map.get("idea_id"))
        expressions = _expressions_for_idea(idea_map, fields_explore, fields_cooldown)
        for expression, mutation_kind in expressions:
            normalized = _normalize_expression(expression)
            ok, reason = is_safe_expression(expression)
            if not ok:
                blocked.append(_blocked(idea_id, expression, reason))
                continue
            if normalized in seen:
                blocked.append(_blocked(idea_id, expression, "duplicate_expression"))
                continue
            if len(candidates) >= max_candidates:
                blocked.append(_blocked(idea_id, expression, "max_candidates_reached"))
                continue
            seen.add(normalized)
            candidate = _candidate_row(
                idea_map,
                expression,
                mutation_kind,
                recommendation_source,
                len(candidates) + 1,
                field_evidence=field_evidence,
                transform_evidence=transform_evidence,
                min_evidence=min_evidence,
            )
            candidates.append(candidate)
    return candidates, blocked


def _expressions_for_idea(
    idea: Mapping[str, Any], fields_explore: Sequence[str], fields_cooldown: Sequence[str]
) -> list[tuple[str, str]]:
    pattern = _text(idea.get("proposed_expression_pattern"))
    fields = [field for field in _list(idea.get("fields")) if _text(field) and _text(field) not in fields_cooldown]
    transforms = [_text(transform) for transform in _list(idea.get("transforms")) if _text(transform) in SAFE_OPERATORS]
    windows = [_text(window) for window in _list(idea.get("windows")) if _text(window)]
    if not fields and fields_explore:
        fields = list(fields_explore[:2])
    concrete_pattern = pattern
    for cooldown_field in fields_cooldown:
        if cooldown_field and cooldown_field in concrete_pattern:
            concrete_pattern = _replace_field(concrete_pattern, cooldown_field, fields[0]) if fields else ""
    expressions: list[tuple[str, str]] = []
    if concrete_pattern:
        expressions.append((concrete_pattern, "base_pattern"))
    if concrete_pattern and _looks_concrete_expression(concrete_pattern):
        for window in mutate_windows(windows):
            expressions.append((_replace_first_window(concrete_pattern, window), f"window_{window}"))
        for transform in mutate_transforms(transforms):
            expressions.append((_replace_transform(concrete_pattern, transform), f"transform_{transform}"))
        for field in fields_explore[:3]:
            if field not in fields_cooldown and fields:
                expressions.append((_replace_field(concrete_pattern, fields[0], field), f"field_{field}"))
    return _dedupe_pairs([(expr, kind) for expr, kind in expressions if _text(expr)])


def _candidate_row(
    idea: Mapping[str, Any],
    expression: str,
    mutation_kind: str,
    recommendation_source: str,
    ordinal: int,
    *,
    field_evidence: Mapping[str, Mapping[str, Any]] | None = None,
    transform_evidence: Mapping[str, Mapping[str, Any]] | None = None,
    min_evidence: int = 3,
) -> dict[str, Any]:
    idea_id = _text(idea.get("idea_id")) or f"idea_{ordinal:03d}"
    prefix = "fallback_idea" if recommendation_source == "rule_based_fallback" else "llm_idea"
    digest = hashlib.sha1(f"{idea_id}|{expression}".encode("utf-8")).hexdigest()[:12]
    risk_flags = _list(idea.get("risk_flags"))
    if recommendation_source == "rule_based_fallback" and "rule_based_fallback" not in risk_flags:
        risk_flags.append("rule_based_fallback")
    if not _looks_concrete_expression(expression) and "abstract_template_idea" not in risk_flags:
        risk_flags.append("abstract_template_idea")
    risk_flags.extend(_candidate_evidence_risk_flags(idea, field_evidence or {}, transform_evidence or {}, min_evidence))
    risk_flags = list(dict.fromkeys(_text(flag) for flag in risk_flags if _text(flag)))
    safe_to_simulate = _looks_concrete_expression(expression)
    return {
        "candidate_id": f"{prefix}_{digest}",
        "template_id": f"evolved_{idea_id}",
        "parent_template_id": _text(idea.get("base_template_id")),
        "source_recommendation_id": idea_id,
        "idea_id": idea_id,
        "expression": expression,
        "expression_pattern": _text(idea.get("proposed_expression_pattern")),
        "field_list": _list(idea.get("fields")),
        "transform_list": _list(idea.get("transforms")),
        "window_list": _list(idea.get("windows")),
        "priority": int(_number(idea.get("priority")) or ordinal),
        "confidence": _cap_confidence(_text(idea.get("confidence")) or "low", recommendation_source),
        "rationale": _text(idea.get("rationale")),
        "risk_flags": risk_flags,
        "expected_behavior": _text(idea.get("expected_behavior")),
        "provenance": {
            "created_by": "P8B",
            "recommendation_source": recommendation_source,
            "mutation_kind": mutation_kind,
        },
        "safe_to_simulate": safe_to_simulate,
        "blocked_reason": "" if safe_to_simulate else "abstract_template_idea",
    }


def _blocked(idea_id: str, expression: str, reason: str) -> dict[str, Any]:
    return {"idea_id": idea_id, "expression": expression, "blocked_reason": reason, "safe_to_simulate": False}


def _replace_first_window(expression: str, window: str) -> str:
    return re.sub(r"(?<=,)\s*\d+\s*(?=\))", window, expression, count=1)


def _replace_transform(expression: str, transform: str) -> str:
    operators = re.findall(r"\b(ts_[A-Za-z_]+)\s*\(", expression)
    if not operators:
        return expression
    return expression.replace(f"{operators[-1]}(", f"{transform}(", 1)


def _replace_field(expression: str, old_field: str, new_field: str) -> str:
    return expression.replace(old_field, new_field, 1)


def _template_evidence_index(template_rows: Sequence[Mapping[str, Any]], context: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    index = {_text(row.get("template_id")): row for row in template_rows if _text(row.get("template_id"))}
    for row in _list(context.get("template_performance_summary")):
        mapped = _mapping(row)
        template_id = _text(mapped.get("template_id"))
        if template_id and template_id not in index:
            index[template_id] = mapped
    return index


def _field_actions(recommendations: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    return {_text(row.get("field")): _mapping(row) for row in _list(recommendations.get("field_actions")) if _text(_mapping(row).get("field"))}


def _signal_evidence_index(rows: Sequence[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    index: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        name = _text(row.get("name") or row.get("field") or row.get("transform") or row.get("operator") or row.get("window"))
        if name:
            index[name] = row
    return index


def _candidate_evidence_risk_flags(
    idea: Mapping[str, Any],
    field_evidence: Mapping[str, Mapping[str, Any]],
    transform_evidence: Mapping[str, Mapping[str, Any]],
    min_evidence: int,
) -> list[str]:
    flags: list[str] = []
    for field in _list(idea.get("fields")):
        row = _mapping(field_evidence.get(_text(field)))
        evidence_count = _evidence_count(row)
        if row and evidence_count < min_evidence:
            flags.append("field_mutate_carefully")
    for transform in _list(idea.get("transforms")):
        row = _mapping(transform_evidence.get(_text(transform)))
        evidence_count = _evidence_count(row)
        if row and evidence_count < min_evidence:
            flags.append("transform_exploratory_low_evidence")
    return flags


def _evidence_count(row: Mapping[str, Any]) -> int:
    for key in ("evidence_count", "sample_count", "samples", "count", "n"):
        value = _number(row.get(key))
        if value is not None:
            return int(value)
    return 0


def _looks_concrete_expression(expression: str) -> bool:
    text = _text(expression)
    if not text:
        return False
    placeholders = {"FIELD", "LOOKBACK", "SHORT_LOOKBACK", "LONG_LOOKBACK", "DATA_FIELD", "OPERATOR"}
    return not any(token in text for token in placeholders)


def _iter_recommendation_text(value: Any, prefix: str = "root") -> Iterable[tuple[str, str]]:
    if isinstance(value, Mapping):
        for key, nested in value.items():
            key_text = _text(key)
            if key_text == "safety":
                continue
            yield from _iter_recommendation_text(nested, f"{prefix}.{key_text}")
    elif isinstance(value, list):
        for index, nested in enumerate(value):
            yield from _iter_recommendation_text(nested, f"{prefix}[{index}]")
    elif isinstance(value, str):
        yield prefix, value


def _known_expression_set(global_rows: Sequence[Mapping[str, Any]], balanced_rows: Sequence[Mapping[str, Any]]) -> set[str]:
    return {
        _normalize_expression(row.get("expression"))
        for row in list(global_rows) + list(balanced_rows)
        if _text(row.get("expression"))
    }


def _state(
    *,
    generated_at: str,
    recommendation_source: str,
    paths: Mapping[str, str],
    templates_loaded: int,
    template_actions_processed: int,
    candidate_ideas_processed: int,
    evolved_templates_written: int,
    evolved_candidates_written: int,
    blocked_candidates: int,
    safety_violations: Sequence[str],
    min_evidence: int,
) -> dict[str, Any]:
    return {
        "generated_at": generated_at,
        "recommendation_source": recommendation_source,
        "input_paths": dict(paths),
        "templates_loaded": templates_loaded,
        "template_actions_processed": template_actions_processed,
        "candidate_ideas_processed": candidate_ideas_processed,
        "evolved_templates_written": evolved_templates_written,
        "evolved_candidates_written": evolved_candidates_written,
        "blocked_candidates": blocked_candidates,
        "safety_violations": list(safety_violations),
        "min_evidence": min_evidence,
        "next_recommended_phase": "P10_FACTOR_FAMILY_DEDUP_SIMILARITY_CONTROL",
        "assurance": {
            "llm_called": False,
            "api_called": False,
            "worldquant_api_called": False,
            "submit_alpha_called": False,
            "db_modified": False,
            "gui_step4_step5_step6_modified": False,
            "alpha_factory_runtime_modified": False,
        },
    }


def _recommendation_source(recommendations: Mapping[str, Any]) -> str:
    metadata = _mapping(recommendations.get("metadata"))
    return _text(metadata.get("source")) or _text(metadata.get("llm_provider")) or "unknown"


def _cap_confidence(confidence: str, source: str) -> str:
    confidence = confidence if confidence in {"low", "medium", "high"} else "low"
    if source == "rule_based_fallback" and confidence == "high":
        return "medium"
    return confidence


def _risk_flags_for_seed(action: str, evidence_count: int, quality_reject_count: int) -> list[str]:
    flags = []
    if evidence_count < 3:
        flags.append("low_evidence")
    if quality_reject_count >= 3:
        flags.append("repeated_quality_reject")
    if action in {"promote", "mutate"}:
        flags.append("requires_p10_dedup")
    return flags


def _dashboard_digest(dashboard: Mapping[str, Any]) -> dict[str, Any]:
    summary = _mapping(dashboard.get("executive_summary"))
    return {
        "total_unique_queue_ids_observed": summary.get("total_unique_queue_ids_observed"),
        "best_sharpe": summary.get("best_sharpe"),
        "best_fitness": summary.get("best_fitness"),
    }


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise TemplateEvolutionError(f"Invalid JSON file: {path}: {exc}") from exc
    return value if isinstance(value, dict) else {}


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                value = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                rows.append(value)
    return rows


def _load_csv(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def _table(rows: Sequence[Mapping[str, Any]], columns: Sequence[str], limit: int) -> list[str]:
    if not rows:
        return ["No rows."]
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in rows[:limit]:
        lines.append("| " + " | ".join(_cell(row.get(column)) for column in columns) + " |")
    if len(rows) > limit:
        lines.append(f"Showing {limit} of {len(rows)} rows.")
    return lines


def _cell(value: Any) -> str:
    if isinstance(value, list):
        text = ", ".join(str(item) for item in value)
    elif isinstance(value, dict):
        text = json.dumps(value, sort_keys=True)
    else:
        text = "" if value is None else str(value)
    return text.replace("|", "\\|").replace("\n", " ")[:180]


def _top_values(values: Iterable[Any]) -> list[str]:
    counts = Counter(_text(value) for value in values if _text(value))
    return [value for value, _ in counts.most_common(8)]


def _dedupe_pairs(pairs: Sequence[tuple[str, str]]) -> list[tuple[str, str]]:
    seen = set()
    output = []
    for expression, kind in pairs:
        key = _normalize_expression(expression)
        if key not in seen:
            seen.add(key)
            output.append((expression, kind))
    return output


def _normalize_expression(expression: Any) -> str:
    return re.sub(r"\s+", "", _text(expression)).lower()


def _mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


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


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()
