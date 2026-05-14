import json
from pathlib import Path
import subprocess
import sys

from generation_two.tools.build_settings_variant_manual_queue import (
    build_manual_sim_queue,
    render_markdown_summary,
    safe_read_jsonl,
    write_jsonl,
    write_text,
)


def _paths(tmp_path):
    return {
        "safe_plan": tmp_path / "settings_variant_safe_run_plan.jsonl",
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
        "current_settings": {"decay": 0, "neutralization": "INDUSTRY", "truncation": 0.08},
        "proposed_settings": {"decay": 5, "neutralization": "SECTOR", "truncation": 0.03},
        "quality_score": 0.5,
        "risk_score": 0.4,
        "feedback_labels": ["low_fitness"],
        "expected_effect": "Improve fitness by settings-only variant.",
        "safety_status": "planned_only",
        "do_not_submit_directly": True,
        "safety_validation_status": "safe_to_test_later",
    }
    record.update(overrides)
    return record


def _write_fixture(paths, records):
    _write_jsonl(paths["safe_plan"], records)
    paths["policy"].write_text(json.dumps({"policy_status": "blocked"}), encoding="utf-8")
    paths["research_report"].write_text(json.dumps({"blocking_issues": ["generation integration should remain delayed"]}), encoding="utf-8")


def test_missing_safe_plan_handled_safely(tmp_path):
    paths = _paths(tmp_path)
    paths["policy"].write_text("{}", encoding="utf-8")
    paths["research_report"].write_text("{}", encoding="utf-8")

    records, summary = build_manual_sim_queue(paths=paths, seed=42)

    assert records == []
    assert summary["input_file_status"]["safe_plan"]["status"] == "missing"
    assert summary["queue_count"] == 0
    assert any("safe_plan is missing" in warning for warning in summary["risk_warnings"])


def test_malformed_jsonl_skipped_safely(tmp_path):
    path = tmp_path / "mixed.jsonl"
    path.write_text('{"ok": 1}\n{bad-json\n[]\n{"ok": 2}\n', encoding="utf-8")

    records, status = safe_read_jsonl(path)

    assert records == [{"ok": 1}, {"ok": 2}]
    assert status["status"] == "ok"
    assert status["malformed_lines"] == 2
    assert status["skipped_lines"] == 2


def test_safe_record_enters_queue(tmp_path):
    paths = _paths(tmp_path)
    _write_fixture(paths, [_record()])

    records, summary = build_manual_sim_queue(paths=paths, seed=42)

    assert len(records) == 1
    assert records[0]["queue_id"] == "settings_variant_manual_queue_0001"
    assert records[0]["manual_review_required"] is True
    assert summary["queue_count"] == 1


def test_manual_review_and_blocked_records_excluded(tmp_path):
    paths = _paths(tmp_path)
    _write_fixture(
        paths,
        [
            _record(run_plan_id="safe"),
            _record(run_plan_id="review", safety_validation_status="manual_review"),
            _record(run_plan_id="blocked", safety_validation_status="blocked"),
        ],
    )

    records, summary = build_manual_sim_queue(paths=paths, seed=42)

    assert [record["source_run_plan_id"] for record in records] == ["safe"]
    assert summary["skipped_reasons"]["not_safe_to_test_later"] == 2


def test_forbidden_operator_excluded(tmp_path):
    paths = _paths(tmp_path)
    _write_fixture(paths, [_record(expression="quantile(close)"), _record(run_plan_id="safe")])

    records, summary = build_manual_sim_queue(paths=paths, seed=42)

    assert len(records) == 1
    assert summary["skipped_reasons"]["forbidden_operator:quantile"] == 1


def test_missing_proposed_settings_excluded(tmp_path):
    paths = _paths(tmp_path)
    _write_fixture(paths, [_record(proposed_settings=None)])

    records, summary = build_manual_sim_queue(paths=paths, seed=42)

    assert records == []
    assert summary["skipped_reasons"]["missing_proposed_settings"] == 1


def test_auto_flags_are_false(tmp_path):
    paths = _paths(tmp_path)
    _write_fixture(paths, [_record()])

    records, _ = build_manual_sim_queue(paths=paths, seed=42)

    assert records[0]["auto_submit_allowed"] is False
    assert records[0]["auto_simulate_allowed"] is False


def test_deterministic_output_when_seed_is_provided(tmp_path):
    paths = _paths(tmp_path)
    _write_fixture(paths, [_record(run_plan_id="b", alpha_id="b"), _record(run_plan_id="a", alpha_id="a")])

    first_records, first_summary = build_manual_sim_queue(paths=paths, seed=42)
    second_records, second_summary = build_manual_sim_queue(paths=paths, seed=42)

    assert first_records == second_records
    assert first_summary == second_summary
    assert first_records[0]["queued_at"] == "1970-01-01T00:00:00+00:00"
    assert [record["alpha_id"] for record in first_records] == ["a", "b"]


def test_writes_valid_jsonl(tmp_path):
    paths = _paths(tmp_path)
    _write_fixture(paths, [_record()])
    out = tmp_path / "settings_variant_manual_sim_queue.jsonl"

    records, _ = build_manual_sim_queue(paths=paths, seed=42)
    write_jsonl(out, records)

    decoded = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert decoded == records
    assert decoded[0]["ready_for_manual_simulation"] is True


def test_writes_markdown_summary(tmp_path):
    paths = _paths(tmp_path)
    _write_fixture(paths, [_record()])
    summary_out = tmp_path / "settings_variant_manual_sim_queue.md"

    _, summary = build_manual_sim_queue(paths=paths, seed=42)
    write_text(summary_out, render_markdown_summary(summary))

    text = summary_out.read_text(encoding="utf-8")
    assert "# Settings Variant Manual Simulation Queue" in text
    assert "queue_count: 1" in text
    assert "Do not auto-submit" in text


def test_cli_writes_outputs(tmp_path):
    paths = _paths(tmp_path)
    _write_fixture(paths, [_record()])
    out = tmp_path / "settings_variant_manual_sim_queue.jsonl"
    summary_out = tmp_path / "settings_variant_manual_sim_queue.md"
    command = [
        sys.executable,
        "generation_two/tools/build_settings_variant_manual_queue.py",
        "--safe-plan",
        str(paths["safe_plan"]),
        "--policy",
        str(paths["policy"]),
        "--research-report",
        str(paths["research_report"]),
        "--out",
        str(out),
        "--summary-out",
        str(summary_out),
        "--max-items",
        "14",
        "--seed",
        "42",
    ]

    result = subprocess.run(command, check=True, capture_output=True, text=True)

    assert "Settings variant manual simulation queue written" in result.stdout
    assert out.exists()
    assert summary_out.exists()
