import json
from pathlib import Path
import subprocess
import sys

from generation_two.tools.validate_settings_variant_run_plan import (
    classify_record,
    render_markdown_summary,
    safe_read_jsonl,
    validate_settings_variant_run_plan,
    write_jsonl,
    write_text,
)


def _paths(tmp_path):
    return {
        "run_plan": tmp_path / "settings_variant_run_plan.jsonl",
        "policy": tmp_path / "generation_policy.json",
        "research_report": tmp_path / "research_state_report.json",
    }


def _write_jsonl(path, records, extra_lines=None):
    lines = [json.dumps(record) for record in records]
    if extra_lines:
        lines.extend(extra_lines)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _record(**overrides):
    record = {
        "run_plan_id": "settings_variant_run_0001",
        "alpha_id": "alpha_1",
        "expression": "rank(ts_mean(fnd44_cashflow_accruals, 10))",
        "template": "rank(ts_mean(fnd44_cashflow_accruals, 10))",
        "proposed_settings": {"decay": 5, "neutralization": "SECTOR", "truncation": 0.03, "pasteurization": "Off"},
        "quality_score": 0.5,
        "risk_score": 0.4,
        "safety_status": "planned_only",
        "do_not_submit_directly": True,
    }
    record.update(overrides)
    return record


def _write_fixture(paths, records):
    _write_jsonl(paths["run_plan"], records)
    paths["policy"].write_text(json.dumps({"policy_status": "blocked"}), encoding="utf-8")
    paths["research_report"].write_text(json.dumps({"blocking_issues": ["generation integration should remain delayed"]}), encoding="utf-8")


def test_missing_run_plan_handled_safely(tmp_path):
    paths = _paths(tmp_path)
    paths["policy"].write_text("{}", encoding="utf-8")
    paths["research_report"].write_text("{}", encoding="utf-8")

    safe_records, summary = validate_settings_variant_run_plan(paths=paths, seed=42)

    assert safe_records == []
    assert summary["input_file_status"]["run_plan"]["status"] == "missing"
    assert summary["total_records_read"] == 0
    assert any("run_plan is missing" in warning for warning in summary["risk_warnings"])


def test_malformed_jsonl_skipped_safely(tmp_path):
    path = tmp_path / "mixed.jsonl"
    path.write_text('{"ok": 1}\n{bad-json\n[]\n{"ok": 2}\n', encoding="utf-8")

    records, status = safe_read_jsonl(path)

    assert records == [{"ok": 1}, {"ok": 2}]
    assert status["status"] == "ok"
    assert status["malformed_lines"] == 2
    assert status["skipped_lines"] == 2


def test_safe_expression_passes():
    status, reasons = classify_record(_record())

    assert status == "safe_to_test_later"
    assert reasons == ["passes_settings_variant_safety_checks"]


def test_quantile_expression_is_blocked():
    status, reasons = classify_record(_record(expression="zscore(quantile(mdl219_1_actrtn36m - mdl219_1_chgollev))"))

    assert status == "blocked"
    assert "forbidden_operator:quantile" in reasons


def test_trade_when_expression_is_blocked():
    status, reasons = classify_record(_record(expression="trade_when(rank(close) > 0.5, rank(close), -1)"))

    assert status == "blocked"
    assert "forbidden_operator:trade_when" in reasons


def test_missing_proposed_settings_blocked():
    status, reasons = classify_record(_record(proposed_settings=None))

    assert status == "blocked"
    assert "missing_proposed_settings" in reasons


def test_do_not_submit_directly_false_blocked():
    status, reasons = classify_record(_record(do_not_submit_directly=False))

    assert status == "blocked"
    assert "do_not_submit_directly_not_true" in reasons


def test_deterministic_output_when_seed_is_provided(tmp_path):
    paths = _paths(tmp_path)
    _write_fixture(paths, [_record(run_plan_id="a"), _record(run_plan_id="b", expression="quantile(close)")])

    first_records, first_summary = validate_settings_variant_run_plan(paths=paths, seed=42)
    second_records, second_summary = validate_settings_variant_run_plan(paths=paths, seed=42)

    assert first_records == second_records
    assert first_summary == second_summary
    assert first_records[0]["validated_at"] == "1970-01-01T00:00:00+00:00"
    assert first_summary["blocked_count"] == 1


def test_writes_valid_safe_jsonl(tmp_path):
    paths = _paths(tmp_path)
    _write_fixture(paths, [_record(run_plan_id="safe"), _record(run_plan_id="blocked", expression="trade_when(close, close, -1)")])
    out = tmp_path / "settings_variant_safe_run_plan.jsonl"

    safe_records, _ = validate_settings_variant_run_plan(paths=paths, seed=42)
    write_jsonl(out, safe_records)

    decoded = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(decoded) == 1
    assert decoded[0]["run_plan_id"] == "safe"
    assert decoded[0]["safety_validation_status"] == "safe_to_test_later"


def test_writes_markdown_summary(tmp_path):
    paths = _paths(tmp_path)
    _write_fixture(paths, [_record(), _record(expression="quantile(close)")])
    summary_out = tmp_path / "settings_variant_safety_report.md"

    _, summary = validate_settings_variant_run_plan(paths=paths, seed=42)
    write_text(summary_out, render_markdown_summary(summary))

    text = summary_out.read_text(encoding="utf-8")
    assert "# Settings Variant Safety Report" in text
    assert "safe_to_test_later_count: 1" in text
    assert "blocked_count: 1" in text
    assert "Do not submit automatically" in text


def test_cli_writes_outputs(tmp_path):
    paths = _paths(tmp_path)
    _write_fixture(paths, [_record(run_plan_id="safe"), _record(run_plan_id="blocked", expression="quantile(close)")])
    safe_out = tmp_path / "settings_variant_safe_run_plan.jsonl"
    summary_out = tmp_path / "settings_variant_safety_report.md"
    command = [
        sys.executable,
        "generation_two/tools/validate_settings_variant_run_plan.py",
        "--run-plan",
        str(paths["run_plan"]),
        "--policy",
        str(paths["policy"]),
        "--research-report",
        str(paths["research_report"]),
        "--safe-out",
        str(safe_out),
        "--summary-out",
        str(summary_out),
        "--seed",
        "42",
    ]

    result = subprocess.run(command, check=True, capture_output=True, text=True)

    assert "Settings variant safe run plan written" in result.stdout
    assert safe_out.exists()
    assert summary_out.exists()
