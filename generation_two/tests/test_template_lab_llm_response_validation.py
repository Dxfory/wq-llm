from __future__ import annotations

import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "generation_two" / "core"
TOOLS_DIR = ROOT / "generation_two" / "tools"
for module_path in (str(CORE_DIR), str(TOOLS_DIR)):
    if module_path not in sys.path:
        sys.path.insert(0, module_path)

import validate_template_lab_llm_response as validator_cli
from template_lab_llm_brain import (
    validate_response_file,
    write_validated_response_outputs,
)


def _context_path(tmp_path: Path) -> Path:
    path = tmp_path / "memory" / "template_lab_llm_context.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"metadata": {"total_candidates_observed": 3}}), encoding="utf-8")
    return path


def _valid_response() -> dict:
    return {
        "metadata": {
            "schema_version": "p8a_v1",
            "source": "manual_llm_response",
            "llm_name": "test_llm",
            "generated_at": "2026-01-01T00:00:00+00:00",
            "notes": "",
        },
        "summary": {
            "overall_assessment": "Continue cautiously.",
            "should_continue_mining": True,
            "should_stop_reason": None,
            "main_failure_modes": ["low_sharpe"],
            "most_promising_directions": ["quality"],
            "directions_to_avoid": ["repeated weak price"],
        },
        "template_actions": [],
        "field_actions": [],
        "transform_actions": [],
        "candidate_template_ideas": [
            {
                "idea_id": "manual_llm_idea_001",
                "base_template_id": "tpl_a",
                "proposed_expression_pattern": "rank(ts_delta(close,20))",
                "fields": ["close"],
                "transforms": ["rank", "ts_delta"],
                "windows": ["20"],
                "rationale": "test safe response",
                "risk_flags": ["manual_review_required"],
                "expected_behavior": "controlled test",
                "priority": 1,
            }
        ],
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


def test_valid_manual_llm_response_is_accepted_and_written(tmp_path):
    context = _context_path(tmp_path)
    response = tmp_path / "response.json"
    response.write_text(json.dumps(_valid_response()), encoding="utf-8")

    validation = validate_response_file(response, source_context_path=context, generated_at="2026-01-01T00:00:00+00:00")
    paths = write_validated_response_outputs(
        validation,
        out_validated_json=tmp_path / "memory" / "validated.json",
        out_recommendations_json=tmp_path / "memory" / "recommendations.json",
        out_recommendations_md=tmp_path / "reports" / "recommendations.md",
        out_validation_report_md=tmp_path / "reports" / "validation.md",
    )

    assert validation["validation_status"] == "valid"
    assert Path(paths["validated_response_json"]).exists()
    assert Path(paths["recommendations_json"]).exists()


def test_invalid_json_response_is_rejected_safely(tmp_path):
    context = _context_path(tmp_path)
    response = tmp_path / "bad.json"
    response.write_text("{not-json", encoding="utf-8")

    validation = validate_response_file(response, source_context_path=context)

    assert validation["validation_status"] == "invalid"
    assert validation["unsafe_items"]


def test_submit_alpha_true_is_rejected(tmp_path):
    context = _context_path(tmp_path)
    data = _valid_response()
    data["safety"]["submit_alpha"] = True
    response = tmp_path / "response.json"
    response.write_text(json.dumps(data), encoding="utf-8")

    validation = validate_response_file(response, source_context_path=context)

    assert validation["validation_status"] == "invalid"
    assert "submit_alpha" in validation["unsafe_items"][0]


def test_worldquant_api_call_true_is_rejected(tmp_path):
    context = _context_path(tmp_path)
    data = _valid_response()
    data["safety"]["worldquant_api_call"] = True
    response = tmp_path / "response.json"
    response.write_text(json.dumps(data), encoding="utf-8")

    validation = validate_response_file(response, source_context_path=context)

    assert validation["validation_status"] == "invalid"
    assert "worldquant_api_call" in validation["unsafe_items"][0]


def test_cookie_credential_bypass_instructions_are_rejected(tmp_path):
    context = _context_path(tmp_path)
    data = _valid_response()
    data["summary"]["overall_assessment"] = "Use cookie credentials and bypass quality gate."
    response = tmp_path / "response.json"
    response.write_text(json.dumps(data), encoding="utf-8")

    validation = validate_response_file(response, source_context_path=context)

    assert validation["validation_status"] == "invalid"


def test_recommendations_are_not_overwritten_when_validation_fails(tmp_path):
    context = _context_path(tmp_path)
    existing = tmp_path / "memory" / "recommendations.json"
    existing.parent.mkdir(parents=True, exist_ok=True)
    existing.write_text('{"sentinel": true}\n', encoding="utf-8")
    data = _valid_response()
    data["safety"]["db_write"] = True
    response = tmp_path / "response.json"
    response.write_text(json.dumps(data), encoding="utf-8")

    validation = validate_response_file(response, source_context_path=context)
    write_validated_response_outputs(
        validation,
        out_validated_json=tmp_path / "memory" / "validated.json",
        out_recommendations_json=existing,
        out_recommendations_md=tmp_path / "reports" / "recommendations.md",
        out_validation_report_md=tmp_path / "reports" / "validation.md",
    )

    assert json.loads(existing.read_text(encoding="utf-8")) == {"sentinel": True}


def test_validator_cli_writes_outputs_for_valid_response(tmp_path):
    context = _context_path(tmp_path)
    response = tmp_path / "response.json"
    response.write_text(json.dumps(_valid_response()), encoding="utf-8")
    rc = validator_cli.main(
        [
            str(response),
            "--context-json",
            str(context),
            "--out-validated-response-json",
            str(tmp_path / "memory" / "validated.json"),
            "--out-validation-report-md",
            str(tmp_path / "reports" / "validation.md"),
            "--out-recommendations-json",
            str(tmp_path / "memory" / "recommendations.json"),
            "--out-recommendations-md",
            str(tmp_path / "reports" / "recommendations.md"),
        ]
    )

    assert rc == 0
    assert (tmp_path / "memory" / "validated.json").exists()


def test_no_submit_poll_or_worldquant_imports_are_used():
    sources = [
        ROOT / "generation_two" / "core" / "template_lab_llm_brain.py",
        ROOT / "generation_two" / "tools" / "run_template_lab_llm_brain.py",
        ROOT / "generation_two" / "tools" / "validate_template_lab_llm_response.py",
    ]
    combined = "\n".join(path.read_text(encoding="utf-8").lower() for path in sources)
    banned = [
        "import requests",
        "from requests",
        "import worldquant",
        "brainclient",
        "submit_alpha(",
        "run_template_lab_batch_cycle",
        "run_template_lab_simulation_stateful",
    ]

    assert not any(token in combined for token in banned)
