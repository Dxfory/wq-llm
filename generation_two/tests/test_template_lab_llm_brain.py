from __future__ import annotations

import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "generation_two" / "core"
TOOLS_DIR = ROOT / "generation_two" / "tools"
for module_path in (str(CORE_DIR), str(TOOLS_DIR)):
    if module_path not in sys.path:
        sys.path.insert(0, str(module_path))

import run_template_lab_llm_brain as brain_cli
from template_lab_llm_brain import (
    RecommendationValidationError,
    build_prompt_package,
    parse_response_file,
    run_export_prompt_only,
    run_prompt_only,
    run_response_file_mode,
)


def _context() -> dict:
    return {
        "metadata": {
            "total_candidates_observed": 4,
            "simulation_successes": 3,
            "quality_reject_count": 3,
            "submit_review_count": 0,
            "unknown_review_count": 0,
            "best_sharpe": 0.54,
            "best_fitness": 0.16,
            "current_chunk": "balanced_0004",
            "recommended_next_command": "python generation_two\\tools\\run_template_lab_batch_cycle.py --chunk-id balanced_0004 --dry-run --verbose",
        },
        "current_system_state": {
            "safe_to_continue_p6": True,
            "missing_metrics_exist": True,
            "next_operational_action": "Run fetch-missing-alpha-details",
        },
        "top_alpha_samples": {
            "top_by_sharpe": [
                {
                    "queue_id": "q1",
                    "chunk_id": "balanced_0004",
                    "template_id": "tpl_a",
                    "alpha_id": "alpha_q1",
                    "expression": "rank(ts_zscore(anl10_cpsnormal_increase_fy1,20))",
                    "sharpe": 0.54,
                    "fitness": 0.11,
                    "returns": 0.07,
                    "turnover": 0.2,
                    "drawdown": 0.1,
                    "margin": 0.001,
                    "quality_decision": "quality_reject",
                    "quality_reason": "low_sharpe",
                }
            ],
            "worst_by_sharpe": [
                {
                    "queue_id": "q2",
                    "chunk_id": "balanced_0004",
                    "template_id": "tpl_b",
                    "alpha_id": "alpha_q2",
                    "expression": "rank(ts_mean(anl10_cpsfq1_pred_surps_v2_2364,10))",
                    "sharpe": -0.4,
                    "fitness": -0.1,
                    "returns": -0.02,
                    "turnover": 0.3,
                    "drawdown": 0.4,
                    "margin": -0.001,
                    "quality_decision": "quality_reject",
                    "quality_reason": "low_sharpe",
                }
            ],
        },
        "template_performance_summary": [
            {
                "template_id": "tpl_a",
                "samples": 2,
                "max_sharpe": 0.54,
                "max_fitness": 0.11,
                "quality_reject_count": 2,
                "LLM_context_label": "promising_but_insufficient",
                "interpretation": "tpl_a has a relative bright spot but only 2/3 evidence samples; mutate cautiously.",
            },
            {
                "template_id": "tpl_b",
                "samples": 3,
                "max_sharpe": 0.1,
                "max_fitness": 0.01,
                "quality_reject_count": 3,
                "LLM_context_label": "avoid_for_now",
                "interpretation": "tpl_b has enough weak evidence and repeated low_sharpe outcomes; cool down for now.",
            },
        ],
        "field_performance_summary": [
            {
                "name": "anl10_cpsnormal_increase_fy1",
                "samples": 3,
                "suggested_action": "explore_more",
                "interpretation": "explore controlled variants",
                "best_expression": "rank(ts_zscore(anl10_cpsnormal_increase_fy1,20))",
            }
        ],
        "transform_window_summary": [
            {
                "kind": "transform",
                "name": "ts_zscore",
                "samples": 3,
                "suggested_action": "explore_more",
                "interpretation": "explore controlled variants",
                "best_queue_id": "q1",
            },
            {
                "kind": "window",
                "name": "window_10",
                "samples": 3,
                "suggested_action": "cool_down",
                "interpretation": "reduce repeated weak window",
                "best_queue_id": "q2",
            },
        ],
        "failure_patterns": [{"pattern": "low_sharpe", "count": 3}],
        "exploration_hypotheses": [
            {
                "hypothesis_id": "H1",
                "rationale": "test analyst revision",
                "suggested_template_ids": ["tpl_a"],
                "suggested_fields": ["anl10_cpsnormal_increase_fy1"],
                "suggested_transforms": ["ts_zscore"],
                "suggested_windows": ["20"],
                "risk_flags": ["weak_evidence"],
            }
        ],
        "avoid_list": {
            "templates_to_cool_down": ["tpl_b"],
            "fields_to_cool_down": ["anl10_cpsfq1_pred_surps_v2_2364"],
            "transforms_to_reduce": ["window_10"],
        },
        "machine_readable_recommendations": {
            "continue_p6": True,
            "stop_reason": "",
            "next_phase": "P8A_LLM_ALPHA_MINING_BRAIN",
        },
    }


def _write_context(tmp_path: Path) -> tuple[Path, Path]:
    context_json = tmp_path / "memory" / "template_lab_llm_context.json"
    context_md = tmp_path / "reports" / "template_lab_llm_context.md"
    context_json.parent.mkdir(parents=True, exist_ok=True)
    context_md.parent.mkdir(parents=True, exist_ok=True)
    context_json.write_text(json.dumps(_context()), encoding="utf-8")
    context_md.write_text("# Context\n", encoding="utf-8")
    return context_json, context_md


def _valid_response() -> dict:
    return {
        "metadata": {"mode": "response_file", "llm_provider": "manual", "schema_version": "p8a_v1", "source": "manual_llm_response"},
        "summary": {
            "overall_assessment": "Continue cautiously.",
            "should_continue_mining": True,
            "should_stop_reason": None,
            "main_failure_modes": ["low_sharpe"],
            "most_promising_directions": ["analyst revision"],
            "directions_to_avoid": ["weak earnings surprise"],
        },
        "template_actions": [
            {
                "template_id": "tpl_a",
                "action": "mutate",
                "confidence": "low",
                "reason": "best sample but weak evidence",
                "evidence": {"sample_count": 2, "best_sharpe": 0.54, "best_fitness": 0.11, "quality_reject_count": 2},
            }
        ],
        "field_actions": [
            {
                "field": "anl10_cpsnormal_increase_fy1",
                "action": "explore_more",
                "confidence": "medium",
                "reason": "relative best field",
                "suggested_transforms": ["ts_zscore"],
                "suggested_windows": ["20"],
            }
        ],
        "transform_actions": [
            {
                "transform": "ts_zscore",
                "action": "increase",
                "confidence": "medium",
                "reason": "relative best transform",
                "suggested_pairings": ["anl10_cpsnormal_increase_fy1"],
            }
        ],
        "candidate_template_ideas": [
            {
                "idea_id": "llm_idea_001",
                "base_template_id": "tpl_a",
                "proposed_expression_pattern": "rank(ts_zscore(anl10_cpsnormal_increase_fy1,20))",
                "fields": ["anl10_cpsnormal_increase_fy1"],
                "transforms": ["rank", "ts_zscore"],
                "windows": ["20"],
                "rationale": "controlled mutation",
                "risk_flags": ["weak_evidence"],
                "expected_behavior": "slightly smoother analyst revision signal",
                "priority": 1,
            }
        ],
        "next_batch_plan": {"target_candidate_count": 4, "exploration_share": 0.25, "mutation_share": 0.5, "control_share": 0.25, "notes": "small batch"},
        "safety": {"submit_alpha": False, "worldquant_api_call": False, "simulation_submit_or_poll": False, "db_write": False, "requires_human_review": True},
    }


def test_export_prompt_writes_prompt_and_response_template_outputs(tmp_path):
    context_json, context_md = _write_context(tmp_path)

    result = run_export_prompt_only(
        context_path=context_json,
        context_md_path=context_md,
        out_prompt_md=tmp_path / "reports" / "prompt.md",
        out_prompt_json=tmp_path / "memory" / "prompt.json",
        generated_at="2026-01-01T00:00:00+00:00",
    )

    assert Path(result["paths"]["prompt_md"]).exists()
    assert Path(result["paths"]["prompt_json"]).exists()
    assert Path(result["paths"]["response_template_json"]).exists()
    assert Path(result["paths"]["response_template_md"]).exists()


def test_prompt_only_creates_prompt_and_recommendation_outputs(tmp_path):
    context_json, context_md = _write_context(tmp_path)

    result = run_prompt_only(
        context_path=context_json,
        context_md_path=context_md,
        out_prompt_md=tmp_path / "reports" / "prompt.md",
        out_prompt_json=tmp_path / "memory" / "prompt.json",
        out_recommendations_json=tmp_path / "memory" / "recommendations.json",
        out_recommendations_md=tmp_path / "reports" / "recommendations.md",
        generated_at="2026-01-01T00:00:00+00:00",
    )

    assert Path(result["paths"]["prompt_md"]).exists()
    assert Path(result["paths"]["recommendations_md"]).exists()
    assert result["recommendations"]["metadata"]["source"] == "rule_based_fallback"


def test_generated_prompt_includes_context_sections(tmp_path):
    context_json, context_md = _write_context(tmp_path)

    prompt = build_prompt_package(context_path=context_json, context_md_path=context_md)

    assert "Best alpha samples" in prompt["prompt"]
    assert "Failure patterns" in prompt["prompt"]
    assert "Exploration hypotheses" in prompt["prompt"]
    assert "Avoid/cooldown list" in prompt["prompt"]
    assert "first closed-loop fallback next batch was weak" in prompt["prompt"]
    assert "required_output_schema" in prompt


def test_fallback_recommendations_are_marked_rule_based(tmp_path):
    context_json, context_md = _write_context(tmp_path)

    result = run_prompt_only(context_path=context_json, context_md_path=context_md, out_prompt_md=tmp_path / "p.md", out_prompt_json=tmp_path / "p.json", out_recommendations_json=tmp_path / "r.json", out_recommendations_md=tmp_path / "r.md")

    assert result["recommendations"]["metadata"]["source"] == "rule_based_fallback"
    assert result["recommendations"]["metadata"]["llm_provider"] == "none"


def test_response_file_mode_accepts_valid_schema(tmp_path):
    context_json, context_md = _write_context(tmp_path)
    response = tmp_path / "response.json"
    response.write_text(json.dumps(_valid_response()), encoding="utf-8")

    result = run_response_file_mode(response_file=response, context_path=context_json, context_md_path=context_md, out_prompt_md=tmp_path / "p.md", out_prompt_json=tmp_path / "p.json", out_recommendations_json=tmp_path / "r.json", out_recommendations_md=tmp_path / "r.md")

    assert result["recommendations"]["metadata"]["mode"] == "response_file"
    assert result["recommendations"]["metadata"]["source"] == "manual_llm_response"
    assert result["recommendations"]["candidate_template_ideas"][0]["idea_id"] == "llm_idea_001"


def test_response_file_rejects_unsafe_submit_alpha_true(tmp_path):
    context_json, _ = _write_context(tmp_path)
    data = _valid_response()
    data["safety"]["submit_alpha"] = True
    response = tmp_path / "unsafe.json"
    response.write_text(json.dumps(data), encoding="utf-8")

    try:
        parse_response_file(response, source_context_path=context_json)
    except RecommendationValidationError as exc:
        assert "submit_alpha" in str(exc)
    else:
        raise AssertionError("expected safety validation failure")


def test_response_file_rejects_worldquant_api_instruction(tmp_path):
    context_json, _ = _write_context(tmp_path)
    data = _valid_response()
    data["summary"]["overall_assessment"] = "Call WorldQuant API directly for the next batch."
    response = tmp_path / "unsafe.json"
    response.write_text(json.dumps(data), encoding="utf-8")

    try:
        parse_response_file(response, source_context_path=context_json)
    except RecommendationValidationError as exc:
        assert "worldquant" in str(exc).lower()
    else:
        raise AssertionError("expected unsafe text validation failure")


def test_response_file_rejects_simulation_submit_or_poll_true(tmp_path):
    context_json, _ = _write_context(tmp_path)
    data = _valid_response()
    data["safety"]["simulation_submit_or_poll"] = True
    response = tmp_path / "unsafe.json"
    response.write_text(json.dumps(data), encoding="utf-8")

    try:
        parse_response_file(response, source_context_path=context_json)
    except RecommendationValidationError as exc:
        assert "simulation_submit_or_poll" in str(exc)
    else:
        raise AssertionError("expected safety validation failure")


def test_response_file_rejects_db_write_instruction(tmp_path):
    context_json, _ = _write_context(tmp_path)
    data = _valid_response()
    data["summary"]["overall_assessment"] = "Write DB rows directly."
    response = tmp_path / "unsafe.json"
    response.write_text(json.dumps(data), encoding="utf-8")

    try:
        parse_response_file(response, source_context_path=context_json)
    except RecommendationValidationError as exc:
        assert "write" in str(exc).lower() or "db" in str(exc).lower()
    else:
        raise AssertionError("expected unsafe text validation failure")


def test_unsafe_expression_pattern_is_rejected(tmp_path):
    context_json, _ = _write_context(tmp_path)
    data = _valid_response()
    data["candidate_template_ideas"][0]["proposed_expression_pattern"] = "rank(ts_zscore(close,20)); import os"
    response = tmp_path / "unsafe_expr.json"
    response.write_text(json.dumps(data), encoding="utf-8")

    try:
        parse_response_file(response, source_context_path=context_json)
    except RecommendationValidationError as exc:
        assert "unsafe expression" in str(exc)
    else:
        raise AssertionError("expected unsafe expression validation failure")


def test_abstract_expression_pattern_is_marked_non_executable(tmp_path):
    context_json, _ = _write_context(tmp_path)
    data = _valid_response()
    data["candidate_template_ideas"][0]["proposed_expression_pattern"] = "rank(ts_delta(FIELD,LOOKBACK))"
    response = tmp_path / "abstract.json"
    response.write_text(json.dumps(data), encoding="utf-8")

    parsed = parse_response_file(response, source_context_path=context_json)

    assert "non_executable_template_idea" in parsed["candidate_template_ideas"][0]["risk_flags"]


def test_response_file_does_not_merge_by_expression(tmp_path):
    context_json, _ = _write_context(tmp_path)
    data = _valid_response()
    data["candidate_template_ideas"].append(
        {
            **data["candidate_template_ideas"][0],
            "idea_id": "llm_idea_002",
            "base_template_id": "tpl_other",
        }
    )
    response = tmp_path / "response.json"
    response.write_text(json.dumps(data), encoding="utf-8")

    parsed = parse_response_file(response, source_context_path=context_json)

    assert len(parsed["candidate_template_ideas"]) == 2
    assert parsed["candidate_template_ideas"][0]["base_template_id"] != parsed["candidate_template_ideas"][1]["base_template_id"]


def test_candidate_ideas_preserve_fields_transforms_windows(tmp_path):
    context_json, _ = _write_context(tmp_path)
    response = tmp_path / "response.json"
    response.write_text(json.dumps(_valid_response()), encoding="utf-8")

    parsed = parse_response_file(response, source_context_path=context_json)
    idea = parsed["candidate_template_ideas"][0]

    assert idea["fields"] == ["anl10_cpsnormal_increase_fy1"]
    assert idea["transforms"] == ["rank", "ts_zscore"]
    assert idea["windows"] == ["20"]


def test_missing_optional_input_files_do_not_crash_when_context_exists(tmp_path):
    context_json, _ = _write_context(tmp_path)

    prompt = build_prompt_package(context_path=context_json, context_md_path=tmp_path / "missing.md")

    assert prompt["context_markdown_excerpt"] == ""
    assert prompt["context_digest"]["total_candidates_observed"] == 4


def test_invalid_json_response_fails_safely(tmp_path):
    context_json, _ = _write_context(tmp_path)
    response = tmp_path / "bad.json"
    response.write_text("{bad-json", encoding="utf-8")

    try:
        parse_response_file(response, source_context_path=context_json)
    except RecommendationValidationError as exc:
        assert "Invalid JSON" in str(exc)
    else:
        raise AssertionError("expected invalid JSON failure")


def test_no_worldquant_client_or_submit_poll_imports_are_used():
    core_source = (ROOT / "generation_two" / "core" / "template_lab_llm_brain.py").read_text(encoding="utf-8")
    tool_source = (ROOT / "generation_two" / "tools" / "run_template_lab_llm_brain.py").read_text(encoding="utf-8")
    combined = core_source + "\n" + tool_source

    assert "WorldQuantBrain" not in combined
    assert "BrainClient" not in combined
    assert "run_template_lab_batch_cycle" not in combined
    assert "run_template_lab_simulation_stateful" not in combined
    assert "/alphas" not in combined
    assert "/submit" not in combined
    assert not hasattr(brain_cli, "run_template_lab_batch_cycle")


def test_no_submit_alpha_endpoint_or_behavior_is_introduced():
    source = (ROOT / "generation_two" / "core" / "template_lab_llm_brain.py").read_text(encoding="utf-8").lower()

    assert "submit_alpha(" not in source
    assert "submit-alpha" not in source
    assert "/submit" not in source


def test_cli_execute_llm_is_disabled_unless_explicit_and_fails_when_used(tmp_path):
    context_json, context_md = _write_context(tmp_path)

    code = brain_cli.main(["--context-json", str(context_json), "--context-md", str(context_md), "--execute-llm"])

    assert code == 2


def test_tests_do_not_call_external_llm_or_api(tmp_path):
    context_json, context_md = _write_context(tmp_path)

    code = brain_cli.main(
        [
            "--context-json",
            str(context_json),
            "--context-md",
            str(context_md),
            "--out-prompt-md",
            str(tmp_path / "prompt.md"),
            "--out-prompt-json",
            str(tmp_path / "prompt.json"),
            "--out-recommendations-json",
            str(tmp_path / "recommendations.json"),
            "--out-recommendations-md",
            str(tmp_path / "recommendations.md"),
        ]
    )

    assert code == 0
    recommendations = json.loads((tmp_path / "recommendations.json").read_text(encoding="utf-8"))
    assert recommendations["safety"]["worldquant_api_call"] is False
    assert recommendations["safety"]["submit_alpha"] is False
