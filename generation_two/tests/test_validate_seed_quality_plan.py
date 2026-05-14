import json
import subprocess
import sys

from generation_two.tools.validate_seed_quality_plan import (
    render_markdown,
    safe_read_json,
    safe_read_jsonl,
    validate_seed_quality_plan,
    write_jsonl,
    write_text,
)


def _paths(tmp_path):
    return {
        "plan": tmp_path / "seed_quality_improvement_plan.jsonl",
        "settings_evidence": tmp_path / "settings_variant_evidence.json",
        "research_report": tmp_path / "research_state_report.json",
        "policy": tmp_path / "generation_policy.json",
    }


def _write_jsonl(path, records, extra_lines=None):
    lines = [json.dumps(record) for record in records]
    if extra_lines:
        lines.extend(extra_lines)
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _plan(**overrides):
    record = {
        "plan_id": "plan_001",
        "source_alpha_id": "alpha_a",
        "source_expression": "ts_rank(field_a, 10)",
        "proposed_variant_expression": "ts_rank(field_a, 20)",
        "variant_type": "lookback_10_to_20",
        "primary_field_family": "analyst yearly forecast",
        "structure_family_key": "ts_rank(FAMILY,LB_10)",
        "quality_score": 0.8,
        "risk_score": 0.2,
        "planner_status": "planned_only",
        "do_not_submit_directly": True,
        "simulation_required": True,
    }
    record.update(overrides)
    return record


def _settings_evidence():
    return {
        "invalid_fields": [{"field": "fnd44_cashflow_accruals"}],
        "generation_policy_recommendations": {
            "avoid_invalid_fields": ["fnd44_cashflow_accruals"],
            "enable_step12_generation_integration": False,
        },
    }


def _write_sidecars(paths):
    paths["settings_evidence"].write_text(json.dumps(_settings_evidence()), encoding="utf-8")
    paths["research_report"].write_text(json.dumps({"correlation_proxy_summary": {"invalid_fields": ["fnd44_cashflow_accruals"]}}), encoding="utf-8")
    paths["policy"].write_text(json.dumps({"delay_generation_integration": True}), encoding="utf-8")


def _write_complete_fixture(paths):
    _write_sidecars(paths)
    _write_jsonl(
        paths["plan"],
        [
            _plan(plan_id="plan_valid", proposed_variant_expression="ts_rank(field_a, 20)"),
            _plan(plan_id="plan_quantile", proposed_variant_expression="zscore(quantile(field_a))"),
            _plan(plan_id="plan_bad_field", proposed_variant_expression="rank(ts_mean(fnd44_cashflow_accruals, 10))"),
            _plan(plan_id="plan_malformed", proposed_variant_expression="rank(ts_mean(field_a, 10)"),
            _plan(plan_id="plan_duplicate", proposed_variant_expression=" ts_rank( field_a , 20 ) "),
        ],
    )


def test_missing_plan_handled_safely(tmp_path):
    paths = _paths(tmp_path)
    _write_sidecars(paths)

    safe_queue, summary = validate_seed_quality_plan(paths=paths, seed=42)

    assert safe_queue == []
    assert summary["input_file_status"]["plan"]["status"] == "missing"
    assert summary["total_plans_read"] == 0
    assert summary["safe_count"] == 0


def test_malformed_jsonl_skipped_safely(tmp_path):
    paths = _paths(tmp_path)
    _write_sidecars(paths)
    _write_jsonl(paths["plan"], [_plan()], extra_lines=["{bad-json", "[]"])

    safe_queue, summary = validate_seed_quality_plan(paths=paths, seed=42)

    assert len(safe_queue) == 1
    assert summary["input_file_status"]["plan"]["malformed_lines"] == 2
    assert summary["total_plans_read"] == 1


def test_safe_readers_handle_malformed_inputs(tmp_path):
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{bad", encoding="utf-8")
    bad_jsonl = tmp_path / "bad.jsonl"
    bad_jsonl.write_text('{"ok": 1}\n{bad\n[]\n', encoding="utf-8")

    payload, json_status = safe_read_json(bad_json)
    records, jsonl_status = safe_read_jsonl(bad_jsonl)

    assert payload is None
    assert json_status["status"] == "malformed"
    assert records == [{"ok": 1}]
    assert jsonl_status["malformed_lines"] == 2


def test_forbidden_operator_blocked(tmp_path):
    paths = _paths(tmp_path)
    _write_sidecars(paths)
    _write_jsonl(paths["plan"], [_plan(proposed_variant_expression="zscore(quantile(field_a))")])

    safe_queue, summary = validate_seed_quality_plan(paths=paths, seed=42)

    assert safe_queue == []
    assert summary["blocked_reason_distribution"]["forbidden_term:quantile"] == 1


def test_invalid_field_blocked(tmp_path):
    paths = _paths(tmp_path)
    _write_sidecars(paths)
    _write_jsonl(paths["plan"], [_plan(proposed_variant_expression="rank(ts_mean(fnd44_cashflow_accruals, 10))")])

    safe_queue, summary = validate_seed_quality_plan(paths=paths, seed=42)

    assert safe_queue == []
    assert summary["blocked_reason_distribution"]["invalid_field:fnd44_cashflow_accruals"] == 1


def test_malformed_parentheses_blocked(tmp_path):
    paths = _paths(tmp_path)
    _write_sidecars(paths)
    _write_jsonl(paths["plan"], [_plan(proposed_variant_expression="rank(ts_mean(field_a, 10)")])

    safe_queue, summary = validate_seed_quality_plan(paths=paths, seed=42)

    assert safe_queue == []
    assert summary["blocked_reason_distribution"]["malformed_parentheses"] == 1


def test_duplicate_proposed_expression_deduped(tmp_path):
    paths = _paths(tmp_path)
    _write_sidecars(paths)
    _write_jsonl(
        paths["plan"],
        [
            _plan(plan_id="plan_1", proposed_variant_expression="ts_rank(field_a, 20)"),
            _plan(plan_id="plan_2", source_alpha_id="alpha_b", proposed_variant_expression=" ts_rank( field_a , 20 ) "),
        ],
    )

    safe_queue, summary = validate_seed_quality_plan(paths=paths, seed=42)

    assert len(safe_queue) == 1
    assert summary["duplicate_count"] == 1
    assert summary["blocked_reason_distribution"]["duplicate_proposed_variant_expression"] == 1


def test_valid_plan_enters_safe_queue(tmp_path):
    paths = _paths(tmp_path)
    _write_sidecars(paths)
    _write_jsonl(paths["plan"], [_plan()])

    safe_queue, summary = validate_seed_quality_plan(paths=paths, seed=42)

    assert len(safe_queue) == 1
    assert summary["safe_count"] == 1
    assert safe_queue[0]["safety_validation_status"] == "safe_to_test_later"
    assert safe_queue[0]["manual_review_required"] is True


def test_auto_flags_are_false(tmp_path):
    paths = _paths(tmp_path)
    _write_sidecars(paths)
    _write_jsonl(paths["plan"], [_plan()])

    safe_queue, _ = validate_seed_quality_plan(paths=paths, seed=42)

    assert safe_queue[0]["auto_submit_allowed"] is False
    assert safe_queue[0]["auto_simulate_allowed"] is False
    assert safe_queue[0]["do_not_submit_directly"] is True
    assert safe_queue[0]["simulation_required"] is True


def test_required_fields_are_enforced(tmp_path):
    paths = _paths(tmp_path)
    _write_sidecars(paths)
    _write_jsonl(
        paths["plan"],
        [
            _plan(source_alpha_id=None),
            _plan(proposed_variant_expression=None),
            _plan(planner_status="draft"),
            _plan(do_not_submit_directly=False),
            _plan(simulation_required=False),
        ],
    )

    safe_queue, summary = validate_seed_quality_plan(paths=paths, seed=42)

    assert safe_queue == []
    assert summary["blocked_reason_distribution"]["missing_source_alpha_id"] == 1
    assert summary["blocked_reason_distribution"]["missing_proposed_variant_expression"] == 1
    assert summary["blocked_reason_distribution"]["planner_status_not_planned_only"] == 1
    assert summary["blocked_reason_distribution"]["do_not_submit_directly_not_true"] == 1
    assert summary["blocked_reason_distribution"]["simulation_required_not_true"] == 1


def test_complexity_checks_block_risky_records(tmp_path):
    paths = _paths(tmp_path)
    _write_sidecars(paths)
    deep_expr = "rank(zscore(ts_mean(ts_rank(ts_zscore(ts_mean(field_a, 5), 10), 20), 5)))"
    many_new = "rank(zscore(ts_mean(ts_rank(field_a, 10), 5)))"
    _write_jsonl(
        paths["plan"],
        [
            _plan(plan_id="deep", proposed_variant_expression=deep_expr),
            _plan(plan_id="many_new", source_expression="field_a", proposed_variant_expression=many_new),
        ],
    )

    safe_queue, summary = validate_seed_quality_plan(paths=paths, seed=42)

    assert safe_queue == []
    assert summary["blocked_reason_distribution"]["nesting_depth_too_high"] == 1
    assert summary["blocked_reason_distribution"]["too_many_new_operators"] == 2


def test_deterministic_output_with_seed(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)

    first_queue, first_summary = validate_seed_quality_plan(paths=paths, seed=42)
    second_queue, second_summary = validate_seed_quality_plan(paths=paths, seed=42)

    assert first_queue == second_queue
    assert first_summary == second_summary
    assert all(item["created_at"] == "1970-01-01T00:00:00+00:00" for item in first_queue)


def test_writes_valid_jsonl_and_markdown_summary(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)
    out = tmp_path / "safe_queue.jsonl"
    summary_out = tmp_path / "safety_report.md"

    safe_queue, summary = validate_seed_quality_plan(paths=paths, seed=42)
    write_jsonl(out, safe_queue)
    write_text(summary_out, render_markdown(summary))

    loaded = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    markdown = summary_out.read_text(encoding="utf-8")
    assert loaded == safe_queue
    assert "# Seed Quality Plan Safety Report" in markdown
    assert "manual simulate only, do not submit" in markdown
    assert "build manual WQ run sheet" in markdown


def test_cli_writes_outputs_without_runtime_side_effects(tmp_path):
    paths = _paths(tmp_path)
    _write_complete_fixture(paths)
    out = tmp_path / "seed_quality_safe_sim_queue.jsonl"
    summary_out = tmp_path / "seed_quality_safety_report.md"
    command = [
        sys.executable,
        "generation_two/tools/validate_seed_quality_plan.py",
        "--plan",
        str(paths["plan"]),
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
        "--max-items",
        "20",
        "--seed",
        "42",
    ]

    result = subprocess.run(command, check=True, capture_output=True, text=True)

    assert "Seed quality safe simulation queue written" in result.stdout
    assert out.exists()
    assert summary_out.exists()
    assert all(json.loads(line)["auto_submit_allowed"] is False for line in out.read_text(encoding="utf-8").splitlines())
