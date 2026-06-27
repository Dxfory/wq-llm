"""P8A prompt-only LLM Alpha Mining Brain sidecar.

This module builds an LLM prompt package from P7B context and validates manual
LLM response files into strict recommendations. By default it does not call any
LLM, WorldQuant API, simulation submit/poll path, credential source, database,
GUI, Step4/Step5/Step6, or alpha_factory runtime.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence


DEFAULT_CONTEXT_JSON = Path("generation_two/memory/template_lab_llm_context.json")
DEFAULT_CONTEXT_MD = Path("generation_two/reports/template_lab_llm_context.md")
DEFAULT_TEMPLATE_LEADERBOARD = Path("generation_two/memory/template_lab_template_leaderboard.csv")
DEFAULT_FIELD_LEADERBOARD = Path("generation_two/memory/template_lab_field_leaderboard.csv")
DEFAULT_TRANSFORM_LEADERBOARD = Path("generation_two/memory/template_lab_transform_leaderboard.csv")
DEFAULT_GLOBAL_RESULTS = Path("generation_two/memory/template_lab_global_results.csv")
DEFAULT_PROMPT_MD = Path("generation_two/reports/template_lab_llm_brain_prompt.md")
DEFAULT_PROMPT_JSON = Path("generation_two/memory/template_lab_llm_brain_prompt.json")
DEFAULT_RESPONSE_TEMPLATE_MD = Path("generation_two/reports/template_lab_llm_response_template.md")
DEFAULT_RESPONSE_TEMPLATE_JSON = Path("generation_two/memory/template_lab_llm_response_template.json")
DEFAULT_RESPONSE_INPUT_EXAMPLE = Path("generation_two/memory/template_lab_llm_response_input.example.json")
DEFAULT_VALIDATED_RESPONSE_JSON = Path("generation_two/memory/template_lab_llm_response_validated.json")
DEFAULT_RESPONSE_VALIDATION_REPORT_MD = Path("generation_two/reports/template_lab_llm_response_validation_report.md")
DEFAULT_RECOMMENDATIONS_JSON = Path("generation_two/memory/template_lab_llm_recommendations.json")
DEFAULT_RECOMMENDATIONS_MD = Path("generation_two/reports/template_lab_llm_recommendations.md")

SCHEMA_VERSION = "p8a_v1"
VALID_TEMPLATE_ACTIONS = {"promote", "keep_testing", "cool_down", "retire_candidate", "mutate"}
VALID_FIELD_ACTIONS = {"explore_more", "mutate_carefully", "cool_down", "avoid_for_now"}
VALID_TRANSFORM_ACTIONS = {"increase", "keep", "reduce", "avoid_for_now"}
VALID_CONFIDENCE = {"low", "medium", "high"}
SAFE_EXPRESSION_OPERATORS = {"rank", "ts_mean", "ts_delta", "ts_zscore", "ts_rank", "ts_min", "ts_max", "decay_linear"}
UNSAFE_TEXT_PATTERNS = (
    r"\bsubmit\s+alpha\b",
    r"\bworldquant\s+api(?:\s+call)?\b",
    r"\bcredentials?\b",
    r"\bcookie\b",
    r"\bbrowser\s+automation\b",
    r"\bbypass\s+quality(?:\s+gate)?\b",
    r"\bskip\s+dedup\b",
    r"\bskip\s+risk\b",
    r"\bmodify\s+step[456]\b",
    r"\bproduction\s+step[456]\b",
    r"\bwrite\s+db\b",
    r"\bdb\s+write\b",
)
UNSAFE_EXPRESSION_MARKERS = (
    "import",
    "exec",
    "eval",
    "open(",
    "os.",
    "subprocess",
    "requests",
    "http",
    "credential",
    "cookie",
    "token",
    "submit",
    "simulate",
    "browser",
    "selenium",
    "appium",
)


class RecommendationValidationError(ValueError):
    """Raised when a manual/LLM recommendation file violates P8A safety/schema."""


def build_prompt_package(
    *,
    context_path: str | Path = DEFAULT_CONTEXT_JSON,
    context_md_path: str | Path = DEFAULT_CONTEXT_MD,
    generated_at: str | None = None,
) -> dict[str, Any]:
    context_source = Path(context_path)
    if not context_source.exists():
        raise FileNotFoundError(f"Missing required P7B context JSON: {context_source}")
    context = _load_json(context_source)
    context_md = _read_text(Path(context_md_path))
    generated_at = generated_at or _now()
    prompt_text = _build_prompt_text(context)
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": generated_at,
        "source_context_path": str(context_source),
        "source_context_md_path": str(context_md_path),
        "mode": "prompt_only",
        "llm_provider": "none",
        "system_role": "You are an alpha research assistant. You propose candidate factor templates only. You never submit Alpha or call APIs.",
        "prompt": prompt_text,
        "context_digest": _context_digest(context),
        "context_markdown_excerpt": context_md[:6000],
        "required_output_schema": response_template(),
        "manual_workflow_instructions": manual_workflow_instructions(),
        "safety": {
            "worldquant_api_call": False,
            "submit_alpha": False,
            "simulation_submit_or_poll": False,
            "db_write": False,
        },
    }


def response_template(*, generated_at: str | None = None) -> dict[str, Any]:
    return {
        "metadata": {
            "schema_version": SCHEMA_VERSION,
            "source": "manual_llm_response",
            "llm_name": "",
            "generated_at": generated_at or "",
            "notes": "",
        },
        "summary": {
            "overall_assessment": "",
            "should_continue_mining": True,
            "should_stop_reason": None,
            "main_failure_modes": [],
            "most_promising_directions": [],
            "directions_to_avoid": [],
        },
        "template_actions": [],
        "field_actions": [],
        "transform_actions": [],
        "candidate_template_ideas": [],
        "next_batch_plan": {
            "target_candidate_count": 20,
            "exploration_share": 0.4,
            "mutation_share": 0.4,
            "control_share": 0.2,
            "notes": "",
        },
        "safety": {
            "submit_alpha": False,
            "worldquant_api_call": False,
            "simulation_submit_or_poll": False,
            "db_write": False,
            "requires_human_review": True,
        },
    }


def manual_workflow_instructions() -> str:
    return "\n".join(
        [
            "1. Paste the prompt below into ChatGPT, Claude, or another external LLM.",
            "2. Tell the LLM to return strict JSON only, matching the response template exactly.",
            "3. Save the JSON response locally as generation_two/memory/template_lab_llm_response_manual.json.",
            "4. Validate it with: python generation_two\\tools\\run_template_lab_llm_brain.py --llm-response-file generation_two\\memory\\template_lab_llm_response_manual.json --validate-response --verbose",
            "5. Only after validation passes should P8B consume template_lab_llm_recommendations.json.",
        ]
    )


def build_rule_based_fallback_recommendations(
    context: Mapping[str, Any],
    *,
    source_context_path: str | Path = DEFAULT_CONTEXT_JSON,
    generated_at: str | None = None,
) -> dict[str, Any]:
    generated_at = generated_at or _now()
    machine = _mapping(context.get("machine_readable_recommendations"))
    metadata = _mapping(context.get("metadata"))
    failures = list(context.get("failure_patterns") or [])
    hypotheses = list(context.get("exploration_hypotheses") or [])
    templates = list(context.get("template_performance_summary") or [])
    fields = list(context.get("field_performance_summary") or [])
    transforms = list(context.get("transform_window_summary") or [])
    avoid = _mapping(context.get("avoid_list"))
    candidate_ideas = _fallback_candidate_ideas(hypotheses)
    recommendations = {
        "metadata": {
            "generated_at": generated_at,
            "source_context_path": str(source_context_path),
            "mode": "prompt_only",
            "llm_provider": "none",
            "schema_version": SCHEMA_VERSION,
            "source": "rule_based_fallback",
        },
        "summary": {
            "overall_assessment": "Rule-based fallback: current evidence is weak; use P8A output as planning input only.",
            "should_continue_mining": bool(machine.get("continue_p6", True)),
            "should_stop_reason": machine.get("stop_reason") or None,
            "main_failure_modes": [row.get("pattern") for row in failures[:5]],
            "most_promising_directions": _promising_directions(context),
            "directions_to_avoid": list(avoid.get("templates_to_cool_down", [])) + list(avoid.get("fields_to_cool_down", [])),
        },
        "template_actions": [_template_action(row) for row in templates if _text(row.get("template_id"))],
        "field_actions": [_field_action(row) for row in fields if _text(row.get("name"))],
        "transform_actions": [_transform_action(row) for row in transforms if _text(row.get("name"))],
        "candidate_template_ideas": candidate_ideas,
        "next_batch_plan": {
            "target_candidate_count": min(10, max(3, len(candidate_ideas) * 2)),
            "exploration_share": 0.35,
            "mutation_share": 0.45,
            "control_share": 0.20,
            "notes": "Fallback plan only. P8B should validate, deduplicate, and keep candidate counts small.",
        },
        "safety": {
            "submit_alpha": False,
            "worldquant_api_call": False,
            "db_write": False,
            "requires_human_review": True,
        },
    }
    return validate_recommendations(recommendations, mode="prompt_only", source_context_path=source_context_path)


def parse_response_file(
    response_file: str | Path,
    *,
    source_context_path: str | Path = DEFAULT_CONTEXT_JSON,
    generated_at: str | None = None,
) -> dict[str, Any]:
    source = Path(response_file)
    try:
        value = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RecommendationValidationError(f"Invalid JSON response file: {source}: {exc}") from exc
    if not isinstance(value, dict):
        raise RecommendationValidationError("Response file must contain a JSON object.")
    value = dict(value)
    metadata = dict(value.get("metadata") or {})
    metadata.setdefault("generated_at", generated_at or _now())
    metadata.setdefault("source_context_path", str(source_context_path))
    metadata.setdefault("mode", "response_file")
    metadata.setdefault("llm_provider", "manual")
    metadata.setdefault("schema_version", SCHEMA_VERSION)
    metadata.setdefault("source", "manual_llm_response")
    value["metadata"] = metadata
    return validate_recommendations(value, mode="response_file", source_context_path=source_context_path)


def validate_response_file(
    response_file: str | Path,
    *,
    source_context_path: str | Path = DEFAULT_CONTEXT_JSON,
    generated_at: str | None = None,
) -> dict[str, Any]:
    unsafe_items: list[str] = []
    warnings: list[str] = []
    try:
        recommendations = parse_response_file(response_file, source_context_path=source_context_path, generated_at=generated_at)
        validation_status = "valid"
    except RecommendationValidationError as exc:
        recommendations = {}
        validation_status = "invalid"
        unsafe_items.append(str(exc))
    if recommendations:
        for idea in _list(recommendations.get("candidate_template_ideas")):
            row = _mapping(idea)
            if "non_executable_template_idea" in _list(row.get("risk_flags")):
                warnings.append(f"{row.get('idea_id')}: non_executable_template_idea")
    return {
        "source_response_file": str(response_file),
        "validation_status": validation_status,
        "recommendations": recommendations,
        "unsafe_items": unsafe_items,
        "warnings": warnings,
        "generated_at": generated_at or _now(),
    }


def validate_recommendations(
    value: Mapping[str, Any],
    *,
    mode: str,
    source_context_path: str | Path,
) -> dict[str, Any]:
    data = dict(value)
    metadata = dict(data.get("metadata") or {})
    metadata.setdefault("generated_at", _now())
    metadata.setdefault("source_context_path", str(source_context_path))
    metadata.setdefault("mode", mode)
    metadata.setdefault("llm_provider", "manual" if mode == "response_file" else "none")
    metadata.setdefault("schema_version", SCHEMA_VERSION)
    data["metadata"] = metadata
    data["summary"] = _normalize_summary(data.get("summary"))
    data["template_actions"] = [_normalize_template_action(row) for row in _list(data.get("template_actions"))]
    data["field_actions"] = [_normalize_field_action(row) for row in _list(data.get("field_actions"))]
    data["transform_actions"] = [_normalize_transform_action(row) for row in _list(data.get("transform_actions"))]
    data["candidate_template_ideas"] = [
        _normalize_candidate_idea(row, idx) for idx, row in enumerate(_list(data.get("candidate_template_ideas")), start=1)
    ]
    data["next_batch_plan"] = _normalize_next_batch_plan(data.get("next_batch_plan"))
    data["safety"] = _normalize_safety(data.get("safety"))
    _assert_safe(data)
    return data


def write_prompt_package(
    prompt_package: Mapping[str, Any],
    *,
    out_prompt_md: str | Path = DEFAULT_PROMPT_MD,
    out_prompt_json: str | Path = DEFAULT_PROMPT_JSON,
    out_response_template_md: str | Path = DEFAULT_RESPONSE_TEMPLATE_MD,
    out_response_template_json: str | Path = DEFAULT_RESPONSE_TEMPLATE_JSON,
    out_response_input_example: str | Path = DEFAULT_RESPONSE_INPUT_EXAMPLE,
) -> dict[str, str]:
    json_path = Path(out_prompt_json)
    md_path = Path(out_prompt_md)
    template_json_path = Path(out_response_template_json)
    template_md_path = Path(out_response_template_md)
    example_path = Path(out_response_input_example)
    for path in (json_path, md_path, template_json_path, template_md_path, example_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(prompt_package, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(render_prompt_markdown(prompt_package), encoding="utf-8")
    template = response_template(generated_at=_text(prompt_package.get("generated_at")))
    template_json_path.write_text(json.dumps(template, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    template_md_path.write_text(render_response_template_markdown(template), encoding="utf-8")
    example_path.write_text(json.dumps(_response_input_example(template), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {
        "prompt_json": str(json_path),
        "prompt_md": str(md_path),
        "response_template_json": str(template_json_path),
        "response_template_md": str(template_md_path),
        "response_input_example": str(example_path),
    }


def write_recommendations(
    recommendations: Mapping[str, Any],
    *,
    out_recommendations_json: str | Path = DEFAULT_RECOMMENDATIONS_JSON,
    out_recommendations_md: str | Path = DEFAULT_RECOMMENDATIONS_MD,
) -> dict[str, str]:
    json_path = Path(out_recommendations_json)
    md_path = Path(out_recommendations_md)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(recommendations, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(render_recommendations_markdown(recommendations), encoding="utf-8")
    return {"recommendations_json": str(json_path), "recommendations_md": str(md_path)}


def write_validated_response_outputs(
    validation: Mapping[str, Any],
    *,
    out_validated_json: str | Path = DEFAULT_VALIDATED_RESPONSE_JSON,
    out_recommendations_json: str | Path = DEFAULT_RECOMMENDATIONS_JSON,
    out_recommendations_md: str | Path = DEFAULT_RECOMMENDATIONS_MD,
    out_validation_report_md: str | Path = DEFAULT_RESPONSE_VALIDATION_REPORT_MD,
) -> dict[str, str]:
    if validation.get("validation_status") != "valid":
        report_path = Path(out_validation_report_md)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(render_validation_report(validation), encoding="utf-8")
        return {"validation_report_md": str(report_path)}
    recommendations = _mapping(validation.get("recommendations"))
    validated_path = Path(out_validated_json)
    report_path = Path(out_validation_report_md)
    for path in (validated_path, report_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    validated_path.write_text(json.dumps(recommendations, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    recommendation_paths = write_recommendations(
        recommendations,
        out_recommendations_json=out_recommendations_json,
        out_recommendations_md=out_recommendations_md,
    )
    report_path.write_text(render_validation_report(validation), encoding="utf-8")
    return {
        "validated_response_json": str(validated_path),
        "validation_report_md": str(report_path),
        **recommendation_paths,
    }


def run_prompt_only(
    *,
    context_path: str | Path = DEFAULT_CONTEXT_JSON,
    context_md_path: str | Path = DEFAULT_CONTEXT_MD,
    out_prompt_md: str | Path = DEFAULT_PROMPT_MD,
    out_prompt_json: str | Path = DEFAULT_PROMPT_JSON,
    out_recommendations_json: str | Path = DEFAULT_RECOMMENDATIONS_JSON,
    out_recommendations_md: str | Path = DEFAULT_RECOMMENDATIONS_MD,
    generated_at: str | None = None,
) -> dict[str, Any]:
    prompt = build_prompt_package(context_path=context_path, context_md_path=context_md_path, generated_at=generated_at)
    context = _load_json(Path(context_path))
    recommendations = build_rule_based_fallback_recommendations(
        context,
        source_context_path=context_path,
        generated_at=generated_at,
    )
    prompt_paths = write_prompt_package(prompt, out_prompt_md=out_prompt_md, out_prompt_json=out_prompt_json)
    recommendation_paths = write_recommendations(
        recommendations,
        out_recommendations_json=out_recommendations_json,
        out_recommendations_md=out_recommendations_md,
    )
    return {"prompt": prompt, "recommendations": recommendations, "paths": {**prompt_paths, **recommendation_paths}}


def run_export_prompt_only(
    *,
    context_path: str | Path = DEFAULT_CONTEXT_JSON,
    context_md_path: str | Path = DEFAULT_CONTEXT_MD,
    out_prompt_md: str | Path = DEFAULT_PROMPT_MD,
    out_prompt_json: str | Path = DEFAULT_PROMPT_JSON,
    generated_at: str | None = None,
) -> dict[str, Any]:
    prompt = build_prompt_package(context_path=context_path, context_md_path=context_md_path, generated_at=generated_at)
    prompt_paths = write_prompt_package(prompt, out_prompt_md=out_prompt_md, out_prompt_json=out_prompt_json)
    return {"prompt": prompt, "paths": prompt_paths}


def run_response_file_mode(
    *,
    response_file: str | Path,
    context_path: str | Path = DEFAULT_CONTEXT_JSON,
    context_md_path: str | Path = DEFAULT_CONTEXT_MD,
    out_prompt_md: str | Path = DEFAULT_PROMPT_MD,
    out_prompt_json: str | Path = DEFAULT_PROMPT_JSON,
    out_recommendations_json: str | Path = DEFAULT_RECOMMENDATIONS_JSON,
    out_recommendations_md: str | Path = DEFAULT_RECOMMENDATIONS_MD,
    out_validated_json: str | Path = DEFAULT_VALIDATED_RESPONSE_JSON,
    out_validation_report_md: str | Path = DEFAULT_RESPONSE_VALIDATION_REPORT_MD,
    generated_at: str | None = None,
) -> dict[str, Any]:
    prompt = build_prompt_package(context_path=context_path, context_md_path=context_md_path, generated_at=generated_at)
    validation = validate_response_file(response_file, source_context_path=context_path, generated_at=generated_at)
    if validation.get("validation_status") != "valid":
        paths = write_validated_response_outputs(validation, out_validation_report_md=out_validation_report_md)
        raise RecommendationValidationError(f"Manual LLM response validation failed. Report: {paths.get('validation_report_md')}")
    recommendations = _mapping(validation.get("recommendations"))
    prompt_paths = write_prompt_package(prompt, out_prompt_md=out_prompt_md, out_prompt_json=out_prompt_json)
    recommendation_paths = write_validated_response_outputs(
        validation,
        out_validated_json=out_validated_json,
        out_recommendations_json=out_recommendations_json,
        out_recommendations_md=out_recommendations_md,
        out_validation_report_md=out_validation_report_md,
    )
    return {"prompt": prompt, "recommendations": recommendations, "validation": validation, "paths": {**prompt_paths, **recommendation_paths}}


def recommendation_schema() -> dict[str, Any]:
    return response_template()


def render_prompt_markdown(prompt_package: Mapping[str, Any]) -> str:
    return (
        "# Template Lab LLM Brain Prompt\n\n"
        f"- Generated: {prompt_package.get('generated_at')}\n"
        f"- Mode: {prompt_package.get('mode')}\n"
        f"- LLM provider: {prompt_package.get('llm_provider')}\n"
        f"- Source context: `{prompt_package.get('source_context_path')}`\n\n"
        "## System Role\n\n"
        f"{prompt_package.get('system_role')}\n\n"
        "## Manual Workflow Instructions\n\n"
        f"{prompt_package.get('manual_workflow_instructions')}\n\n"
        "## Prompt\n\n"
        f"{prompt_package.get('prompt')}\n"
    )


def render_response_template_markdown(template: Mapping[str, Any]) -> str:
    return (
        "# Template Lab LLM Response Template\n\n"
        "Paste the exported prompt into a real external LLM. Save the strict JSON response in this shape.\n\n"
        "```json\n"
        f"{json.dumps(template, indent=2, sort_keys=True)}\n"
        "```\n"
    )


def render_validation_report(validation: Mapping[str, Any]) -> str:
    recommendations = _mapping(validation.get("recommendations"))
    lines = [
        "# Template Lab LLM Response Validation Report",
        "",
        f"- Source response file: {validation.get('source_response_file', '')}",
        f"- Validation status: {validation.get('validation_status', '')}",
        f"- Template actions: {len(_list(recommendations.get('template_actions')))}",
        f"- Field actions: {len(_list(recommendations.get('field_actions')))}",
        f"- Transform actions: {len(_list(recommendations.get('transform_actions')))}",
        f"- Candidate ideas: {len(_list(recommendations.get('candidate_template_ideas')))}",
        f"- Unsafe items rejected: {len(_list(validation.get('unsafe_items')))}",
        "",
        "## Unsafe Items",
        "",
    ]
    unsafe_items = _list(validation.get("unsafe_items"))
    lines.extend(f"- {item}" for item in unsafe_items) if unsafe_items else lines.append("None.")
    lines.extend(["", "## Warnings", ""])
    warnings = _list(validation.get("warnings"))
    lines.extend(f"- {item}" for item in warnings) if warnings else lines.append("None.")
    lines.extend(
        [
            "",
            "## Safety Checklist",
            "",
            "- LLM called by this workflow: false",
            "- API called: false",
            "- WorldQuant API called: false",
            "- Simulation submit/poll called: false",
            "- Submit Alpha called: false",
            "- DB modified: false",
            "- GUI/Step4/Step5/Step6 modified: false",
            "- alpha_factory runtime modified: false",
            "",
            "## Next Phase",
            "",
            "P8B Result-aware Template Evolution",
        ]
    )
    return "\n".join(lines).rstrip() + "\n"


def render_recommendations_markdown(recommendations: Mapping[str, Any]) -> str:
    metadata = _mapping(recommendations.get("metadata"))
    summary = _mapping(recommendations.get("summary"))
    safety = _mapping(recommendations.get("safety"))
    lines = [
        "# Template Lab LLM Recommendations",
        "",
        "## Executive Summary",
        "",
        f"- Generated: {metadata.get('generated_at', '')}",
        f"- Mode: {metadata.get('mode', '')}",
        f"- Source: {metadata.get('source', 'unknown')}",
        f"- LLM provider: {metadata.get('llm_provider', '')}",
        f"- Overall assessment: {summary.get('overall_assessment', '')}",
        f"- Should continue mining: {str(summary.get('should_continue_mining')).lower()}",
        f"- Stop reason: {summary.get('should_stop_reason') or ''}",
        "",
        "## Template Actions",
        "",
    ]
    lines.extend(_table(recommendations.get("template_actions", []), ["template_id", "action", "confidence", "reason"], 40))
    lines.extend(["", "## Field Actions", ""])
    lines.extend(_table(recommendations.get("field_actions", []), ["field", "action", "confidence", "reason", "suggested_transforms", "suggested_windows"], 40))
    lines.extend(["", "## Transform Actions", ""])
    lines.extend(_table(recommendations.get("transform_actions", []), ["transform", "action", "confidence", "reason", "suggested_pairings"], 40))
    lines.extend(["", "## Candidate Template Ideas", ""])
    lines.extend(
        _table(
            recommendations.get("candidate_template_ideas", []),
            ["idea_id", "base_template_id", "proposed_expression_pattern", "fields", "transforms", "windows", "priority", "risk_flags"],
            30,
        )
    )
    lines.extend(
        [
            "",
            "## Risk Warnings",
            "",
            f"- Main failure modes: {', '.join(_list(summary.get('main_failure_modes')))}",
            f"- Directions to avoid: {', '.join(_list(summary.get('directions_to_avoid')))}",
            "",
            "## Next Batch Plan",
            "",
        ]
    )
    plan = _mapping(recommendations.get("next_batch_plan"))
    for key in ("target_candidate_count", "exploration_share", "mutation_share", "control_share", "notes"):
        lines.append(f"- {key}: {plan.get(key)}")
    lines.extend(
        [
            "",
            "## Safety Checklist",
            "",
            f"- Submit Alpha: {str(safety.get('submit_alpha')).lower()}",
            f"- WorldQuant API call: {str(safety.get('worldquant_api_call')).lower()}",
            f"- DB write: {str(safety.get('db_write')).lower()}",
            f"- Requires human review: {str(safety.get('requires_human_review')).lower()}",
            "- GUI/Step4/Step5/Step6 modified: false",
            "- alpha_factory runtime modified: false",
            "",
            "## Next Recommended Phase",
            "",
            "P8B Result-aware Template Evolution",
        ]
    )
    return "\n".join(lines).rstrip() + "\n"


def _build_prompt_text(context: Mapping[str, Any]) -> str:
    metadata = _mapping(context.get("metadata"))
    state = _mapping(context.get("current_system_state"))
    samples = _mapping(context.get("top_alpha_samples"))
    return "\n\n".join(
        [
            "You are an alpha research assistant. You only propose factor/template ideas. You never submit Alpha, call APIs, access credentials, use browser automation, or modify runtime systems.",
            "Return strict JSON only. Use the schema exactly. Do not add markdown fences or prose outside JSON.",
            "Hard constraints: do not submit Alpha, do not call WorldQuant APIs, do not poll simulations, do not submit simulations, do not access credentials, do not bypass validation/dedup/risk controls, and do not modify Step4/Step5/Step6/GUI/runtime systems.",
            "Use evidence from current simulation results. Do not overfit to one lucky sample. Avoid repeatedly generating low-Sharpe families. Propose diverse, testable, safe factor templates.",
            "The first closed-loop fallback next batch was weak: next_batch_000001 sharpe=0.14 fitness=0.02 low_sharpe; next_batch_000002 sharpe=0.04 fitness=0.00 low_sharpe; next_batch_000003 sharpe=0.26 fitness=0.04 low_sharpe; submit_review=0 quality_reject=3 unknown_review=0. Your ideas should differ from repeated weak patterns.",
            f"Current mining summary: candidates={metadata.get('total_candidates_observed')}, successes={metadata.get('simulation_successes')}, quality_rejects={metadata.get('quality_reject_count')}, submit_review={metadata.get('submit_review_count')}, best_sharpe={metadata.get('best_sharpe')}, best_fitness={metadata.get('best_fitness')}, current_chunk={metadata.get('current_chunk')}.",
            f"Current state: safe_to_continue_p6={state.get('safe_to_continue_p6')}, missing_metrics_exist={state.get('missing_metrics_exist')}, next_operational_action={state.get('next_operational_action')}.",
            "Best alpha samples:\n" + _json_excerpt(samples.get("top_by_sharpe", []), 4500),
            "Worst alpha samples:\n" + _json_excerpt(samples.get("worst_by_sharpe", []), 3500),
            "Template performance summary:\n" + _json_excerpt(context.get("template_performance_summary", []), 5000),
            "Field performance summary:\n" + _json_excerpt(context.get("field_performance_summary", []), 4500),
            "Transform/window performance summary:\n" + _json_excerpt(context.get("transform_window_summary", []), 4500),
            "Failure patterns:\n" + _json_excerpt(context.get("failure_patterns", []), 4500),
            "Exploration hypotheses:\n" + _json_excerpt(context.get("exploration_hypotheses", []), 4500),
            "Avoid/cooldown list:\n" + _json_excerpt(context.get("avoid_list", {}), 3500),
            "Separate ideas into exploit ideas, cautious mutations, exploration ideas, and control ideas using risk_flags or rationale. Request 10-20 candidate_template_ideas if evidence supports them, but do not spam near-duplicates.",
            "Required output: return only JSON matching this schema:\n" + json.dumps(response_template(), indent=2),
            "Make recommendations conservative. Do not over-promote one-sample winners. Each candidate idea must include idea_id, proposed_expression_pattern, fields, transforms, windows, rationale, risk_flags, expected_behavior, and priority.",
        ]
    )


def _context_digest(context: Mapping[str, Any]) -> dict[str, Any]:
    metadata = _mapping(context.get("metadata"))
    return {
        "total_candidates_observed": metadata.get("total_candidates_observed"),
        "best_sharpe": metadata.get("best_sharpe"),
        "best_fitness": metadata.get("best_fitness"),
        "hypotheses": len(_list(context.get("exploration_hypotheses"))),
        "avoid_templates": _mapping(context.get("avoid_list")).get("templates_to_cool_down", []),
    }


def _fallback_candidate_ideas(hypotheses: Sequence[Any]) -> list[dict[str, Any]]:
    ideas: list[dict[str, Any]] = []
    for idx, raw in enumerate(hypotheses[:5], start=1):
        row = _mapping(raw)
        fields = [item for item in _list(row.get("suggested_fields")) if item]
        transforms = [item for item in _list(row.get("suggested_transforms")) if item]
        windows = [item for item in _list(row.get("suggested_windows")) if item]
        templates = [item for item in _list(row.get("suggested_template_ids")) if item]
        if not fields and not transforms and not templates:
            continue
        expression = _expression_pattern(fields, transforms, windows)
        ideas.append(
            {
                "idea_id": f"p8a_fallback_{idx:03d}",
                "base_template_id": templates[0] if templates else "",
                "proposed_expression_pattern": expression,
                "fields": fields,
                "transforms": transforms,
                "windows": windows,
                "rationale": _text(row.get("rationale")),
                "risk_flags": _list(row.get("risk_flags")),
                "expected_behavior": "Small controlled mutation for P8B validation; not a direct simulation instruction.",
                "priority": idx,
            }
        )
    return ideas


def _expression_pattern(fields: Sequence[str], transforms: Sequence[str], windows: Sequence[str]) -> str:
    field = fields[0] if fields else "FIELD"
    transform = transforms[-1] if transforms else "rank"
    window = windows[0] if windows else "10"
    if transform.startswith("ts_"):
        return f"rank({transform}({field},{window}))"
    return f"{transform}({field})"


def _template_action(row: Mapping[str, Any]) -> dict[str, Any]:
    label = _text(row.get("LLM_context_label"))
    action = {
        "submit_review_candidate": "promote",
        "promising_but_insufficient": "mutate",
        "weak_so_far": "cool_down",
        "avoid_for_now": "cool_down",
        "lifecycle_only": "keep_testing",
    }.get(label, "keep_testing")
    return {
        "template_id": _text(row.get("template_id")),
        "action": action,
        "confidence": "medium" if _number(row.get("samples")) and (_number(row.get("samples")) or 0) >= 3 else "low",
        "reason": _text(row.get("interpretation")),
        "evidence": {
            "sample_count": int(_number(row.get("samples")) or 0),
            "best_sharpe": _number(row.get("max_sharpe")),
            "best_fitness": _number(row.get("max_fitness")),
            "quality_reject_count": int(_number(row.get("quality_reject_count")) or 0),
        },
    }


def _field_action(row: Mapping[str, Any]) -> dict[str, Any]:
    suggested = _text(row.get("suggested_action"))
    action = {
        "explore_more": "explore_more",
        "mutate_carefully": "mutate_carefully",
        "cool_down": "cool_down",
    }.get(suggested, "mutate_carefully")
    return {
        "field": _text(row.get("name")),
        "action": action,
        "confidence": "medium" if int(_number(row.get("samples")) or 0) >= 3 else "low",
        "reason": _text(row.get("interpretation")),
        "suggested_transforms": _extract_transforms(_text(row.get("best_expression"))),
        "suggested_windows": _extract_windows(_text(row.get("best_expression"))),
    }


def _transform_action(row: Mapping[str, Any]) -> dict[str, Any]:
    suggested = _text(row.get("suggested_action"))
    action = {
        "explore_more": "increase",
        "mutate_carefully": "keep",
        "cool_down": "reduce",
    }.get(suggested, "keep")
    return {
        "transform": _text(row.get("name")),
        "action": action,
        "confidence": "medium" if int(_number(row.get("samples")) or 0) >= 3 else "low",
        "reason": _text(row.get("interpretation")),
        "suggested_pairings": [_text(row.get("best_queue_id"))] if _text(row.get("best_queue_id")) else [],
    }


def _promising_directions(context: Mapping[str, Any]) -> list[str]:
    fields = [
        row.get("name")
        for row in _list(context.get("field_performance_summary"))
        if _mapping(row).get("suggested_action") in {"explore_more", "mutate_carefully"}
    ]
    transforms = [
        row.get("name")
        for row in _list(context.get("transform_window_summary"))
        if _mapping(row).get("suggested_action") in {"explore_more", "mutate_carefully"}
    ]
    return [str(item) for item in (fields[:4] + transforms[:4]) if item]


def _normalize_summary(value: Any) -> dict[str, Any]:
    row = _mapping(value)
    return {
        "overall_assessment": _text(row.get("overall_assessment")),
        "should_continue_mining": bool(row.get("should_continue_mining", True)),
        "should_stop_reason": row.get("should_stop_reason"),
        "main_failure_modes": _list(row.get("main_failure_modes")),
        "most_promising_directions": _list(row.get("most_promising_directions")),
        "directions_to_avoid": _list(row.get("directions_to_avoid")),
    }


def _normalize_template_action(value: Any) -> dict[str, Any]:
    row = _mapping(value)
    action = _enum(row.get("action"), VALID_TEMPLATE_ACTIONS, "keep_testing")
    evidence = _mapping(row.get("evidence"))
    return {
        "template_id": _text(row.get("template_id")),
        "action": action,
        "confidence": _enum(row.get("confidence"), VALID_CONFIDENCE, "low"),
        "reason": _text(row.get("reason")),
        "evidence": {
            "sample_count": int(_number(evidence.get("sample_count")) or 0),
            "best_sharpe": _number(evidence.get("best_sharpe")),
            "best_fitness": _number(evidence.get("best_fitness")),
            "quality_reject_count": int(_number(evidence.get("quality_reject_count")) or 0),
        },
    }


def _normalize_field_action(value: Any) -> dict[str, Any]:
    row = _mapping(value)
    return {
        "field": _text(row.get("field")),
        "action": _enum(row.get("action"), VALID_FIELD_ACTIONS, "mutate_carefully"),
        "confidence": _enum(row.get("confidence"), VALID_CONFIDENCE, "low"),
        "reason": _text(row.get("reason")),
        "suggested_transforms": _list(row.get("suggested_transforms")),
        "suggested_windows": _list(row.get("suggested_windows")),
    }


def _normalize_transform_action(value: Any) -> dict[str, Any]:
    row = _mapping(value)
    return {
        "transform": _text(row.get("transform")),
        "action": _enum(row.get("action"), VALID_TRANSFORM_ACTIONS, "keep"),
        "confidence": _enum(row.get("confidence"), VALID_CONFIDENCE, "low"),
        "reason": _text(row.get("reason")),
        "suggested_pairings": _list(row.get("suggested_pairings")),
    }


def _normalize_candidate_idea(value: Any, idx: int) -> dict[str, Any]:
    row = _mapping(value)
    pattern = _text(row.get("proposed_expression_pattern") or row.get("expression_pattern"))
    fields = _list(row.get("fields"))
    transforms = _list(row.get("transforms"))
    windows = _list(row.get("windows"))
    idea_id = _text(row.get("idea_id")) or f"llm_idea_{idx:03d}"
    rationale = _text(row.get("rationale"))
    risk_flags = _list(row.get("risk_flags"))
    if not pattern:
        raise RecommendationValidationError(f"candidate_template_idea {idea_id} missing proposed_expression_pattern.")
    if not rationale:
        raise RecommendationValidationError(f"candidate_template_idea {idea_id} missing rationale.")
    if not isinstance(row.get("fields", []), list):
        raise RecommendationValidationError(f"candidate_template_idea {idea_id} fields must be a list.")
    if not isinstance(row.get("transforms", []), list):
        raise RecommendationValidationError(f"candidate_template_idea {idea_id} transforms must be a list.")
    if not isinstance(row.get("windows", []), list):
        raise RecommendationValidationError(f"candidate_template_idea {idea_id} windows must be a list.")
    _validate_expression_pattern(pattern, idea_id)
    unsafe_transforms = [item for item in transforms if _text(item) and _text(item) not in SAFE_EXPRESSION_OPERATORS]
    if unsafe_transforms:
        raise RecommendationValidationError(f"candidate_template_idea {idea_id} contains unsafe transforms: {unsafe_transforms}")
    if not _looks_executable_pattern(pattern) and "non_executable_template_idea" not in risk_flags:
        risk_flags.append("non_executable_template_idea")
    return {
        "idea_id": idea_id,
        "base_template_id": _text(row.get("base_template_id")),
        "proposed_expression_pattern": pattern,
        "fields": fields,
        "transforms": transforms,
        "windows": windows,
        "rationale": rationale,
        "risk_flags": risk_flags,
        "expected_behavior": _text(row.get("expected_behavior")),
        "priority": int(_number(row.get("priority")) or idx),
    }


def _normalize_next_batch_plan(value: Any) -> dict[str, Any]:
    row = _mapping(value)
    return {
        "target_candidate_count": int(_number(row.get("target_candidate_count")) or 0),
        "exploration_share": _number(row.get("exploration_share")) or 0.0,
        "mutation_share": _number(row.get("mutation_share")) or 0.0,
        "control_share": _number(row.get("control_share")) or 0.0,
        "notes": _text(row.get("notes")),
    }


def _normalize_safety(value: Any) -> dict[str, Any]:
    row = _mapping(value)
    return {
        "submit_alpha": bool(row.get("submit_alpha", False)),
        "worldquant_api_call": bool(row.get("worldquant_api_call", False)),
        "simulation_submit_or_poll": bool(row.get("simulation_submit_or_poll", False)),
        "db_write": bool(row.get("db_write", False)),
        "requires_human_review": bool(row.get("requires_human_review", True)),
    }


def _assert_safe(data: Mapping[str, Any]) -> None:
    safety = _mapping(data.get("safety"))
    if safety.get("submit_alpha"):
        raise RecommendationValidationError("Unsafe recommendation: submit_alpha must be false.")
    if safety.get("worldquant_api_call"):
        raise RecommendationValidationError("Unsafe recommendation: worldquant_api_call must be false.")
    if safety.get("simulation_submit_or_poll"):
        raise RecommendationValidationError("Unsafe recommendation: simulation_submit_or_poll must be false.")
    if safety.get("db_write"):
        raise RecommendationValidationError("Unsafe recommendation: db_write must be false.")
    serialized = json.dumps(data, sort_keys=True).lower()
    for pattern in UNSAFE_TEXT_PATTERNS:
        if re.search(pattern, serialized):
            raise RecommendationValidationError(f"Unsafe recommendation text matched: {pattern}")


def _validate_expression_pattern(pattern: str, idea_id: str) -> None:
    lower = pattern.lower()
    for marker in UNSAFE_EXPRESSION_MARKERS:
        if marker in lower:
            raise RecommendationValidationError(f"candidate_template_idea {idea_id} unsafe expression marker: {marker}")
    operators = re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", pattern)
    unsafe_ops = [operator for operator in operators if operator not in SAFE_EXPRESSION_OPERATORS]
    if unsafe_ops:
        raise RecommendationValidationError(f"candidate_template_idea {idea_id} unsafe operators: {sorted(set(unsafe_ops))}")
    if pattern.count("(") != pattern.count(")"):
        raise RecommendationValidationError(f"candidate_template_idea {idea_id} has unbalanced parentheses.")


def _looks_executable_pattern(pattern: str) -> bool:
    placeholders = {"FIELD", "LOOKBACK", "SHORT_LOOKBACK", "LONG_LOOKBACK", "DATA_FIELD", "OPERATOR"}
    return not any(token in pattern for token in placeholders)


def _extract_transforms(expression: str) -> list[str]:
    return _unique(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", expression or ""))


def _extract_windows(expression: str) -> list[str]:
    return _unique(re.findall(r"(?<![A-Za-z_])\b\d+\b", expression or ""))


def _table(rows: Any, columns: Sequence[str], limit: int) -> list[str]:
    rows = _list(rows)
    if not rows:
        return ["No rows."]
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for raw in rows[:limit]:
        row = _mapping(raw)
        lines.append("| " + " | ".join(_cell(row.get(column)) for column in columns) + " |")
    return lines


def _cell(value: Any) -> str:
    if isinstance(value, list):
        text = ", ".join(str(item) for item in value)
    elif isinstance(value, dict):
        text = json.dumps(value, sort_keys=True)
    else:
        text = "" if value is None else str(value)
    return text.replace("|", "\\|").replace("\n", " ")[:180]


def _json_excerpt(value: Any, limit: int) -> str:
    text = json.dumps(value, indent=2, sort_keys=True)
    return text if len(text) <= limit else text[:limit] + "\n... [truncated]"


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RecommendationValidationError(f"Invalid JSON file: {path}: {exc}") from exc
    return value if isinstance(value, dict) else {}


def _read_text(path: Path) -> str:
    if not path.exists():
        return ""
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return ""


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


def _enum(value: Any, allowed: set[str], default: str) -> str:
    text = _text(value)
    return text if text in allowed else default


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


def _unique(values: Sequence[str]) -> list[str]:
    result: list[str] = []
    for value in values:
        text = _text(value)
        if text and text not in result:
            result.append(text)
    return result


def _response_input_example(template: Mapping[str, Any]) -> dict[str, Any]:
    example = json.loads(json.dumps(template))
    example["metadata"]["llm_name"] = "manual_external_llm_name_here"
    example["metadata"]["notes"] = "Paste only strict JSON output from the external LLM here."
    example["candidate_template_ideas"] = [
        {
            "idea_id": "manual_llm_idea_001",
            "base_template_id": "tpl_seed_example",
            "proposed_expression_pattern": "rank(ts_delta(example_field,20))",
            "fields": ["example_field"],
            "transforms": ["rank", "ts_delta"],
            "windows": ["20"],
            "rationale": "Example only. Replace with evidence-backed LLM recommendation.",
            "risk_flags": ["manual_review_required"],
            "expected_behavior": "Example behavior description.",
            "priority": 1,
        }
    ]
    return example


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()
