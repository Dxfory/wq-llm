import json
from pathlib import Path
import subprocess
import sys

from generation_two.tools.plan_settings_variant_run import (
    build_settings_variant_run_plan,
    render_markdown_summary,
    safe_read_jsonl,
    write_jsonl,
    write_text,
)


def _paths(tmp_path):
    return {
        "settings_plan": tmp_path / "settings_evolution_plan.jsonl",
        "quality": tmp_path / "ra_quality_scores.jsonl",
        "feedback": tmp_path / "failure_feedback.jsonl",
        "policy": tmp_path / "generation_policy.json",
        "research_report": tmp_path / "research_state_report.json",
    }


def _write_jsonl(path, records, extra_lines=None):
    lines = [json.dumps(record) for record in records]
    if extra_lines:
        lines.extend(extra_lines)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plan(alpha_id, index, **overrides):
    record = {
        "plan_id": f"plan_{index}",
        "source_row_id": index,
        "alpha_id": alpha_id,
        "expression": f"rank(field_{index})",
        "template": f"rank(field_{index})",
        "current_settings": {"decay": 0, "neutralization": "INDUSTRY", "truncation": 0.08, "pasteurization": "On"},
        "proposed_settings": {"decay": 5, "neutralization": "MARKET", "truncation": 0.05, "pasteurization": "Off"},
        "quality_score": 0.6,
        "risk_score": 0.3,
        "priority": "high",
        "action_source": "mutate_light",
        "feedback_labels": ["low_fitness", "high_turnover"],
        "expected_effect": "Improve fitness by settings-only variant.",
        "primary_field_family": "analyst_quarterly_forecast",
        "structure_family_key": f"family_{index}",
    }
    record.update(overrides)
    return record


def _quality(alpha_id, index, **overrides):
    record = {
        "alpha_id": alpha_id,
        "source_row_id": index,
        "action": "mutate_light",
        "quality_score": 0.6,
        "risk_score": 0.3,
        "feedback_labels": ["low_fitness"],
        "expression": f"rank(field_{index})",
    }
    record.update(overrides)
    return record


def _write_fixture(paths, settings_records=None, quality_records=None, feedback_records=None):
    if settings_records is None:
        settings_records = [
            _plan("a1", 1, priority="high", quality_score=0.8, risk_score=0.2),
            _plan("a2", 2, priority="medium", quality_score=0.5, risk_score=0.4),
        ]
    if quality_records is None:
        quality_records = [_quality("a1", 1), _quality("a2", 2)]
    if feedback_records is None:
        feedback_records = [
            {"alpha_id": "a1", "failure_label": "low_fitness"},
            {"alpha_id": "a2", "failure_label": "weight_concentration"},
        ]
    _write_jsonl(paths["settings_plan"], settings_records)
    _write_jsonl(paths["quality"], quality_records)
    _write_jsonl(paths["feedback"], feedback_records)
    paths["policy"].write_text(
        json.dumps(
            {
                "policy_status": "blocked",
                "delay_generation_integration": True,
                "risk_warnings": ["Settings plans exist; run only a small selected experiment, not the full plan"],
            }
        ),
        encoding="utf-8",
    )
    paths["research_report"].write_text(json.dumps({"blocking_issues": ["generation integration should remain delayed"]}), encoding="utf-8")


def test_missing_settings_plan_handled_safely(tmp_path):
    paths = _paths(tmp_path)
    paths["quality"].write_text("", encoding="utf-8")
    paths["feedback"].write_text("", encoding="utf-8")
    paths["policy"].write_text("{}", encoding="utf-8")
    paths["research_report"].write_text("{}", encoding="utf-8")

    records, summary = build_settings_variant_run_plan(paths=paths, seed=42)

    assert records == []
    assert summary["input_file_status"]["settings_plan"]["status"] == "missing"
    assert summary["selected_variant_count"] == 0
    assert any("settings_plan is missing" in warning for warning in summary["risk_warnings"])


def test_malformed_jsonl_skipped_safely(tmp_path):
    path = tmp_path / "mixed.jsonl"
    path.write_text('{"ok": 1}\n{bad-json\n[]\n{"ok": 2}\n', encoding="utf-8")

    records, status = safe_read_jsonl(path)

    assert records == [{"ok": 1}, {"ok": 2}]
    assert status["status"] == "ok"
    assert status["malformed_lines"] == 2
    assert status["skipped_lines"] == 2


def test_selects_high_priority_settings(tmp_path):
    paths = _paths(tmp_path)
    _write_fixture(paths)

    records, summary = build_settings_variant_run_plan(paths=paths, max_variants=20, max_per_alpha=2, seed=42)

    assert records
    assert records[0]["alpha_id"] == "a1"
    assert records[0]["priority"] == "high"
    assert summary["priority_distribution"]["high"] == 1


def test_excludes_reject_action(tmp_path):
    paths = _paths(tmp_path)
    _write_fixture(paths, settings_records=[_plan("a1", 1, action_source="reject")], quality_records=[_quality("a1", 1, action="reject")])

    records, summary = build_settings_variant_run_plan(paths=paths, seed=42)

    assert records == []
    assert summary["skipped_reasons"]["action_not_allowed"] == 1


def test_excludes_malformed_and_unknown_operator_feedback(tmp_path):
    paths = _paths(tmp_path)
    _write_fixture(
        paths,
        settings_records=[
            _plan("a1", 1, feedback_labels=["low_fitness", "malformed_expression"]),
            _plan("a2", 2, feedback_labels=["unknown_operator"]),
        ],
        quality_records=[_quality("a1", 1), _quality("a2", 2)],
    )

    records, summary = build_settings_variant_run_plan(paths=paths, seed=42)

    assert records == []
    assert summary["skipped_reasons"]["severe_feedback_label"] == 2


def test_respects_max_variants(tmp_path):
    paths = _paths(tmp_path)
    settings = [_plan(f"a{i}", i, quality_score=0.9 - i * 0.01) for i in range(1, 8)]
    _write_fixture(paths, settings_records=settings, quality_records=[_quality(f"a{i}", i) for i in range(1, 8)])

    records, summary = build_settings_variant_run_plan(paths=paths, max_variants=3, max_per_alpha=2, seed=42)

    assert len(records) == 3
    assert summary["selected_variant_count"] == 3


def test_respects_max_per_alpha(tmp_path):
    paths = _paths(tmp_path)
    settings = [_plan("same", i, plan_id=f"plan_same_{i}", quality_score=0.8 - i * 0.01) for i in range(1, 6)]
    _write_fixture(paths, settings_records=settings, quality_records=[_quality("same", 1)])

    records, summary = build_settings_variant_run_plan(paths=paths, max_variants=5, max_per_alpha=2, seed=42)

    assert len(records) == 2
    assert all(record["alpha_id"] == "same" for record in records)
    assert summary["skipped_reasons"]["not_selected_due_to_batch_limits"] == 3


def test_deterministic_output_when_seed_is_provided(tmp_path):
    paths = _paths(tmp_path)
    _write_fixture(paths)

    first_records, first_summary = build_settings_variant_run_plan(paths=paths, seed=42)
    second_records, second_summary = build_settings_variant_run_plan(paths=paths, seed=42)

    assert first_records == second_records
    assert first_summary == second_summary
    assert first_records[0]["created_at"] == "1970-01-01T00:00:00+00:00"


def test_writes_valid_jsonl_and_markdown_summary(tmp_path):
    paths = _paths(tmp_path)
    _write_fixture(paths)
    out = tmp_path / "settings_variant_run_plan.jsonl"
    summary_out = tmp_path / "settings_variant_run_plan_summary.md"

    records, summary = build_settings_variant_run_plan(paths=paths, seed=42)
    write_jsonl(out, records)
    write_text(summary_out, render_markdown_summary(summary))

    decoded = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert decoded == records
    assert decoded[0]["safety_status"] == "planned_only"
    assert decoded[0]["do_not_submit_directly"] is True
    assert "# Settings Variant Run Plan Summary" in summary_out.read_text(encoding="utf-8")


def test_cli_does_not_modify_input_files(tmp_path):
    paths = _paths(tmp_path)
    _write_fixture(paths)
    before = {name: Path(path).read_bytes() for name, path in paths.items()}
    out = tmp_path / "settings_variant_run_plan.jsonl"
    summary_out = tmp_path / "settings_variant_run_plan_summary.md"
    command = [
        sys.executable,
        "generation_two/tools/plan_settings_variant_run.py",
        "--settings-plan",
        str(paths["settings_plan"]),
        "--quality",
        str(paths["quality"]),
        "--feedback",
        str(paths["feedback"]),
        "--policy",
        str(paths["policy"]),
        "--research-report",
        str(paths["research_report"]),
        "--out",
        str(out),
        "--summary-out",
        str(summary_out),
        "--max-variants",
        "20",
        "--max-per-alpha",
        "2",
        "--seed",
        "42",
    ]

    result = subprocess.run(command, check=True, capture_output=True, text=True)

    after = {name: Path(path).read_bytes() for name, path in paths.items()}
    assert before == after
    assert "Settings variant run plan written" in result.stdout
    assert out.exists()
    assert summary_out.exists()
