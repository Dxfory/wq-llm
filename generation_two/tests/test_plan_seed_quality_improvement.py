import json
import subprocess
import sys

from generation_two.tools.plan_seed_quality_improvement import (
    build_seed_quality_improvement_plan,
    render_markdown,
    safe_read_json,
    safe_read_jsonl,
    write_jsonl,
    write_text,
)


def _paths(tmp_path):
    return {
        "recommendations": tmp_path / "seed_diversity_recommendations.jsonl",
        "elite_pool": tmp_path / "elite_seed_pool.jsonl",
        "family_memory": tmp_path / "family_memory.jsonl",
        "quality": tmp_path / "ra_quality_scores.jsonl",
        "feedback": tmp_path / "failure_feedback.jsonl",
        "settings_evidence": tmp_path / "settings_variant_evidence.json",
        "research_report": tmp_path / "research_state_report.json",
        "policy": tmp_path / "generation_policy.json",
    }


def _write_jsonl(path, records, extra_lines=None):
    lines = [json.dumps(record) for record in records]
    if extra_lines:
        lines.extend(extra_lines)
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _recommendation(**overrides):
    record = {
        "alpha_id": "alpha_good",
        "seed_key": "alpha_good",
        "recommendation": "mutate_light",
        "quality_score": 0.8,
        "risk_score": 0.2,
        "sharpe": 0.9,
        "primary_field_family": "analyst yearly forecast",
        "structure_family_key": "ts_rank(FAMILY,LB_10)",
        "invalid_fields": [],
    }
    record.update(overrides)
    return record


def _elite(**overrides):
    record = {
        "alpha_id": "alpha_good",
        "source_row_id": 1,
        "expression": "ts_rank(field_a, 10)",
        "template": "ts_rank(field_a, 10)",
        "structure_family_key": "ts_rank(FAMILY,LB_10)",
        "primary_field_family": "analyst yearly forecast",
        "operators": ["ts_rank"],
        "fields": ["field_a"],
        "quality_score": 0.8,
        "risk_score": 0.2,
        "sharpe": 0.9,
        "fitness": 0.4,
    }
    record.update(overrides)
    return record


def _settings_evidence():
    return {
        "invalid_fields": [
            {
                "field": "fnd44_cashflow_accruals",
                "alpha_ids": ["alpha_bad_field"],
            }
        ],
        "variants_to_reject": [{"alpha_id": "alpha_settings_rejected"}],
        "generation_policy_recommendations": {
            "avoid_invalid_fields": ["fnd44_cashflow_accruals"],
            "enable_step12_generation_integration": False,
        },
    }


def _write_complete_fixture(paths):
    _write_jsonl(
        paths["recommendations"],
        [
            _recommendation(alpha_id="alpha_good", seed_key="alpha_good", quality_score=0.8, risk_score=0.2),
            _recommendation(
                alpha_id="alpha_abs",
                seed_key="alpha_abs",
                quality_score=0.7,
                risk_score=0.3,
                structure_family_key="abs(ts_delta(FAMILY,LB_5))",
            ),
            _recommendation(alpha_id="alpha_avoid", seed_key="alpha_avoid", recommendation="avoid_settings_scale"),
            _recommendation(alpha_id="alpha_reject", seed_key="alpha_reject", recommendation="reject_invalid_field"),
            _recommendation(alpha_id="alpha_bad_field", seed_key="alpha_bad_field", quality_score=0.9, risk_score=0.1),
            _recommendation(alpha_id="alpha_quantile", seed_key="alpha_quantile", quality_score=0.85, risk_score=0.2),
        ],
    )
    _write_jsonl(
        paths["elite_pool"],
        [
            _elite(alpha_id="alpha_good", expression="ts_rank(field_a, 10)", template="ts_rank(field_a, 10)", fields=["field_a"], operators=["ts_rank"]),
            _elite(
                alpha_id="alpha_abs",
                expression="abs(ts_delta(field_b, 5))",
                template="abs(ts_delta(field_b, 5))",
                fields=["field_b"],
                operators=["abs", "ts_delta"],
                primary_field_family="analyst normal forecast",
            ),
            _elite(alpha_id="alpha_avoid", expression="ts_rank(field_c, 10)", fields=["field_c"]),
            _elite(alpha_id="alpha_reject", expression="ts_rank(field_d, 10)", fields=["field_d"]),
            _elite(
                alpha_id="alpha_bad_field",
                expression="rank(ts_mean(fnd44_cashflow_accruals, 10))",
                template="rank(ts_mean(fnd44_cashflow_accruals, 10))",
                fields=["fnd44_cashflow_accruals"],
                operators=["rank", "ts_mean"],
            ),
            _elite(
                alpha_id="alpha_quantile",
                expression="zscore(quantile(field_q))",
                template="zscore(quantile(field_q))",
                fields=["field_q"],
                operators=["zscore", "quantile"],
            ),
        ],
    )
    _write_jsonl(paths["family_memory"], [{"structure_family_key": "ts_rank(FAMILY,LB_10)", "recommendation": "keep"}])
    _write_jsonl(
        paths["quality"],
        [
            {"alpha_id": "alpha_good", "quality_score": 0.81, "risk_score": 0.2},
            {"alpha_id": "alpha_abs", "quality_score": 0.71, "risk_score": 0.3},
        ],
    )
    _write_jsonl(paths["feedback"], [{"alpha_id": "alpha_abs", "failure_label": "high_turnover"}])
    paths["settings_evidence"].write_text(json.dumps(_settings_evidence()), encoding="utf-8")
    paths["research_report"].write_text(json.dumps({"invalid_fields": ["fnd44_cashflow_accruals"]}), encoding="utf-8")
    paths["policy"].write_text(
        json.dumps(
            {
                "delay_generation_integration": True,
                "quality_gate_recommendation": {"maximum_risk_score_for_mutation": 0.45},
            }
        ),
        encoding="utf-8",
    )


def test_missing_recommendations_handled_safely(tmp_path):
    paths = _paths(tmp_path)

    plans, summary = build_seed_quality_improvement_plan(paths=paths, seed=42)

    assert plans == []
    assert summary["input_file_status"]["recommendations"]["status"] == "missing"
    assert summary["selected_mutate_light_seed_count"] == 0
    assert summary["generated_plan_count"] == 0
    assert summary["risk_warnings"]


def test_safe_readers_skip_malformed_jsonl_and_json(tmp_path):
    jsonl = tmp_path / "mixed.jsonl"
    jsonl.write_text('{"ok": 1}\n{bad\n[]\n', encoding="utf-8")
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{bad", encoding="utf-8")

    records, jsonl_status = safe_read_jsonl(jsonl)
    payload, json_status = safe_read_json(bad_json)

    assert records == [{"ok": 1}]
    assert jsonl_status["malformed_lines"] == 2
    assert payload is None
    assert json_status["status"] == "malformed"


def test_only_mutate_light_candidates_selected(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)

    plans, summary = build_seed_quality_improvement_plan(paths=paths, seed=42)

    source_ids = {plan["source_alpha_id"] for plan in plans}
    assert "alpha_good" in source_ids
    assert "alpha_abs" in source_ids
    assert "alpha_avoid" not in source_ids
    assert "alpha_reject" not in source_ids
    assert summary["raw_mutate_light_candidate_count"] == 4


def test_invalid_field_excluded(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)

    plans, summary = build_seed_quality_improvement_plan(paths=paths, seed=42)

    assert all(plan["source_alpha_id"] != "alpha_bad_field" for plan in plans)
    assert "fnd44_cashflow_accruals" in summary["invalid_fields_excluded"]
    assert any(item["alpha_id"] == "alpha_bad_field" for item in summary["excluded_candidates"])


def test_forbidden_operator_excluded(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)

    plans, summary = build_seed_quality_improvement_plan(paths=paths, seed=42)

    assert all(plan["source_alpha_id"] != "alpha_quantile" for plan in plans)
    assert "quantile" in summary["forbidden_operators_excluded"]
    assert summary["observed_forbidden_operator_exclusions"]["quantile"] == 1


def test_max_plans_respected(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)

    plans, summary = build_seed_quality_improvement_plan(paths=paths, max_plans=3, max_per_seed=4, seed=42)

    assert len(plans) == 3
    assert summary["generated_plan_count"] == 3


def test_max_per_seed_respected(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)

    plans, summary = build_seed_quality_improvement_plan(paths=paths, max_plans=20, max_per_seed=2, seed=42)

    assert all(count <= 2 for count in summary["plans_per_seed"].values())
    assert len([plan for plan in plans if plan["source_alpha_id"] == "alpha_good"]) <= 2


def test_generated_plans_are_planned_only_and_require_simulation(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)

    plans, _ = build_seed_quality_improvement_plan(paths=paths, seed=42)

    assert plans
    assert all(plan["do_not_submit_directly"] is True for plan in plans)
    assert all(plan["simulation_required"] is True for plan in plans)
    assert all(plan["planner_status"] == "planned_only" for plan in plans)


def test_deterministic_output_with_seed(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)

    first_plans, first_summary = build_seed_quality_improvement_plan(paths=paths, seed=42)
    second_plans, second_summary = build_seed_quality_improvement_plan(paths=paths, seed=42)

    assert first_plans == second_plans
    assert first_summary == second_summary
    assert all(plan["created_at"] == "1970-01-01T00:00:00+00:00" for plan in first_plans)


def test_writes_valid_jsonl_and_markdown_summary(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)
    out = tmp_path / "plan.jsonl"
    summary_out = tmp_path / "summary.md"

    plans, summary = build_seed_quality_improvement_plan(paths=paths, seed=42)
    write_jsonl(out, plans)
    write_text(summary_out, render_markdown(summary, plans))

    loaded = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    markdown = summary_out.read_text(encoding="utf-8")
    assert loaded == plans
    assert "# Seed Quality Improvement Plan" in markdown
    assert "validate plan safety before any simulation" in markdown


def test_cli_writes_outputs_without_runtime_side_effects(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)
    out = tmp_path / "seed_quality_improvement_plan.jsonl"
    summary_out = tmp_path / "seed_quality_improvement_plan_summary.md"
    command = [
        sys.executable,
        "generation_two/tools/plan_seed_quality_improvement.py",
        "--recommendations",
        str(paths["recommendations"]),
        "--elite-pool",
        str(paths["elite_pool"]),
        "--family-memory",
        str(paths["family_memory"]),
        "--quality",
        str(paths["quality"]),
        "--feedback",
        str(paths["feedback"]),
        "--settings-evidence",
        str(paths["settings_evidence"]),
        "--research-report",
        str(paths["research_report"]),
        "--policy",
        str(paths["policy"]),
        "--out",
        str(out),
        "--summary-out",
        str(summary_out),
        "--max-plans",
        "4",
        "--max-per-seed",
        "2",
        "--seed",
        "42",
    ]

    result = subprocess.run(command, check=True, capture_output=True, text=True)

    assert "Seed quality improvement plans written" in result.stdout
    assert out.exists()
    assert summary_out.exists()
    assert all(json.loads(line)["planner_status"] == "planned_only" for line in out.read_text(encoding="utf-8").splitlines())
