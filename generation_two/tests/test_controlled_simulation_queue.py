import json
from pathlib import Path
import subprocess
import sys

from generation_two.tools.build_controlled_simulation_queue import (
    DEFAULT_SETTINGS,
    build_controlled_simulation_queue,
    render_markdown_summary,
    safe_read_jsonl,
    validate_expression,
    write_jsonl,
    write_text,
)


def _paths(tmp_path):
    return {
        "safe_queue": tmp_path / "seed_quality_safe_sim_queue.jsonl",
        "policy": tmp_path / "controlled_simulation_policy.json",
    }


def _write_jsonl(path, records, extra_lines=None):
    lines = [json.dumps(record) for record in records]
    if extra_lines:
        lines.extend(extra_lines)
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _write_policy(path, **overrides):
    policy = {
        "policy_status": "controlled_simulation",
        "auto_simulate_allowed": True,
        "auto_submit_allowed": False,
        "max_concurrent_simulations": 2,
        "max_batch_size": 10,
    }
    policy.update(overrides)
    path.write_text(json.dumps(policy), encoding="utf-8")


def _record(**overrides):
    record = {
        "safe_queue_id": "seed_quality_safe_queue_0001",
        "plan_id": "seed_quality_plan_0001",
        "source_alpha_id": "alpha_1",
        "source_expression": "ts_rank(field_a, 10)",
        "proposed_variant_expression": "ts_rank(field_a, 20)",
        "variant_type": "lookback_10_to_20",
        "primary_field_family": "analyst_yearly_forecast",
        "structure_family_key": "ts_rank(FAMILY,LB_10)",
        "quality_score": 0.8,
        "risk_score": 0.2,
        "safety_validation_status": "safe_to_test_later",
        "do_not_submit_directly": True,
        "simulation_required": True,
        "manual_review_required": True,
        "auto_submit_allowed": False,
        "auto_simulate_allowed": False,
    }
    record.update(overrides)
    return record


def _write_fixture(paths, records=None):
    if records is None:
        records = [_record()]
    _write_jsonl(paths["safe_queue"], records)
    _write_policy(paths["policy"])


def test_missing_safe_queue_handled_safely(tmp_path):
    paths = _paths(tmp_path)
    _write_policy(paths["policy"])

    records, summary = build_controlled_simulation_queue(paths=paths, seed=42)

    assert records == []
    assert summary["input_file_status"]["safe_queue"]["status"] == "missing"
    assert summary["queue_count"] == 0
    assert any("safe_queue is missing" in warning for warning in summary["risk_warnings"])


def test_malformed_jsonl_skipped_safely(tmp_path):
    path = tmp_path / "mixed.jsonl"
    path.write_text('{"ok": 1}\n{bad-json\n[]\n{"ok": 2}\n', encoding="utf-8")

    records, status = safe_read_jsonl(path)

    assert records == [{"ok": 1}, {"ok": 2}]
    assert status["status"] == "ok"
    assert status["malformed_lines"] == 2
    assert status["skipped_lines"] == 2


def test_safe_to_test_later_record_enters_controlled_queue(tmp_path):
    paths = _paths(tmp_path)
    _write_fixture(paths)

    records, summary = build_controlled_simulation_queue(paths=paths, seed=42)

    assert len(records) == 1
    assert records[0]["queue_id"] == "controlled_simulation_queue_0001"
    assert records[0]["expression"] == "ts_rank(field_a, 20)"
    assert records[0]["source_alpha_id"] == "alpha_1"
    assert records[0]["safe_queue_id"] == "seed_quality_safe_queue_0001"
    assert records[0]["status"] == "pending_simulation"
    assert records[0]["auto_submit_allowed"] is False
    assert records[0]["manual_review_required_before_submit"] is True
    assert records[0]["auto_simulate_allowed"] is True
    assert summary["queue_count"] == 1


def test_default_wq_settings_are_attached(tmp_path):
    paths = _paths(tmp_path)
    _write_fixture(paths)

    records, summary = build_controlled_simulation_queue(paths=paths, seed=42)

    assert records[0]["settings"] == DEFAULT_SETTINGS
    assert summary["settings"] == DEFAULT_SETTINGS
    assert records[0]["settings"]["language"] == "Fast Expression"
    assert records[0]["settings"]["instrument_type"] == "Equity"
    assert records[0]["settings"]["region"] == "USA"
    assert records[0]["settings"]["universe"] == "TOP3000"
    assert records[0]["settings"]["delay"] == 1
    assert records[0]["settings"]["neutralization"] == "SECTOR"
    assert records[0]["settings"]["decay"] == 0
    assert records[0]["settings"]["pasteurization"] == "On"
    assert records[0]["settings"]["truncation"] == 0.08


def test_only_safe_to_test_later_records_are_included(tmp_path):
    paths = _paths(tmp_path)
    _write_fixture(
        paths,
        [
            _record(safe_queue_id="seed_quality_safe_queue_0001"),
            _record(safe_queue_id="seed_quality_safe_queue_0002", safety_validation_status="manual_review"),
            _record(safe_queue_id="seed_quality_safe_queue_0003", safety_validation_status="blocked"),
        ],
    )

    records, summary = build_controlled_simulation_queue(paths=paths, seed=42)

    assert [record["safe_queue_id"] for record in records] == ["seed_quality_safe_queue_0001"]
    assert summary["skipped_reasons"]["not_safe_to_test_later"] == 2


def test_hard_blocks_are_excluded(tmp_path):
    paths = _paths(tmp_path)
    _write_fixture(
        paths,
        [
            _record(safe_queue_id="q1", proposed_variant_expression="ts_rank(fnd44_cashflow_accruals, 20)"),
            _record(safe_queue_id="q2", proposed_variant_expression="quantile(close)"),
            _record(safe_queue_id="q3", proposed_variant_expression="trade_when(greater(close, open), close, -1)"),
            _record(safe_queue_id="q4", proposed_variant_expression="self_corr(close, 20)"),
            _record(safe_queue_id="q5", proposed_variant_expression="ts_backfill(close, 20)"),
            _record(safe_queue_id="q6", proposed_variant_expression="bucket(close)"),
            _record(safe_queue_id="q7", proposed_variant_expression="group_rank(close, sector)"),
            _record(safe_queue_id="q8", proposed_variant_expression="vec_avg(close)"),
            _record(safe_queue_id="q9", proposed_variant_expression="reduce_sum(close)"),
            _record(safe_queue_id="q10", proposed_variant_expression="power(close, 2)"),
            _record(safe_queue_id="q11", proposed_variant_expression="signed_power(close, 2)"),
            _record(safe_queue_id="q12", proposed_variant_expression="ts_rank(field_a, 20)"),
        ],
    )

    records, summary = build_controlled_simulation_queue(paths=paths, seed=42)

    assert [record["safe_queue_id"] for record in records] == ["q12"]
    assert summary["skipped_reasons"]["hard_block:fnd44_cashflow_accruals"] == 1
    assert summary["skipped_reasons"]["hard_block:quantile"] == 1
    assert summary["skipped_reasons"]["hard_block:trade_when"] == 1
    assert summary["skipped_reasons"]["hard_block:self_corr"] == 1
    assert summary["skipped_reasons"]["hard_block:ts_backfill"] == 1
    assert summary["skipped_reasons"]["hard_block:bucket"] == 1
    assert summary["skipped_reasons"]["hard_block:group_*"] == 1
    assert summary["skipped_reasons"]["hard_block:vec_*"] == 1
    assert summary["skipped_reasons"]["hard_block:reduce_*"] == 1
    assert summary["skipped_reasons"]["hard_block:power"] == 1
    assert summary["skipped_reasons"]["hard_block:signed_power"] == 1


def test_placeholders_and_malformed_expressions_are_excluded(tmp_path):
    paths = _paths(tmp_path)
    _write_fixture(
        paths,
        [
            _record(safe_queue_id="q1", proposed_variant_expression="ts_rank(DATA_FIELD1, 20)"),
            _record(safe_queue_id="q2", proposed_variant_expression="log(close, 2)"),
            _record(safe_queue_id="q3", proposed_variant_expression="add(close)"),
            _record(safe_queue_id="q4", proposed_variant_expression="ts_rank(close"),
        ],
    )

    records, summary = build_controlled_simulation_queue(paths=paths, seed=42)

    assert records == []
    assert summary["skipped_reasons"]["unreplaced_placeholder"] == 1
    assert summary["skipped_reasons"]["malformed_call:log"] == 1
    assert summary["skipped_reasons"]["malformed_call:add"] == 1
    assert summary["skipped_reasons"]["malformed_parentheses"] == 1


def test_validate_expression_directly_reports_no_errors_for_simple_safe_expression():
    assert validate_expression("rank(ts_mean(close, 10))") == []


def test_max_items_respected_and_deterministic(tmp_path):
    paths = _paths(tmp_path)
    _write_fixture(
        paths,
        [
            _record(safe_queue_id="seed_quality_safe_queue_0002", source_alpha_id="b", proposed_variant_expression="ts_rank(field_b, 20)"),
            _record(safe_queue_id="seed_quality_safe_queue_0001", source_alpha_id="a", proposed_variant_expression="ts_rank(field_a, 20)"),
        ],
    )

    first_records, first_summary = build_controlled_simulation_queue(paths=paths, max_items=1, seed=42)
    second_records, second_summary = build_controlled_simulation_queue(paths=paths, max_items=1, seed=42)

    assert first_records == second_records
    assert first_summary == second_summary
    assert first_records[0]["safe_queue_id"] == "seed_quality_safe_queue_0001"
    assert first_records[0]["queued_at"] == "1970-01-01T00:00:00+00:00"
    assert first_summary["skipped_reasons"]["not_selected_due_to_max_items"] == 1


def test_writes_valid_jsonl_and_markdown_summary(tmp_path):
    paths = _paths(tmp_path)
    _write_fixture(paths)
    out = tmp_path / "controlled_simulation_queue.jsonl"
    summary_out = tmp_path / "controlled_simulation_queue_summary.md"

    records, summary = build_controlled_simulation_queue(paths=paths, seed=42)
    write_jsonl(out, records)
    write_text(summary_out, render_markdown_summary(summary))

    decoded = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
    markdown = summary_out.read_text(encoding="utf-8")
    assert decoded == records
    assert "# Controlled Simulation Queue" in markdown
    assert "queue_count: 1" in markdown
    assert "auto_submit_allowed: false" in markdown


def test_cli_writes_outputs(tmp_path):
    paths = _paths(tmp_path)
    _write_fixture(paths)
    out = tmp_path / "controlled_simulation_queue.jsonl"
    summary_out = tmp_path / "controlled_simulation_queue_summary.md"
    command = [
        sys.executable,
        "generation_two/tools/build_controlled_simulation_queue.py",
        "--safe-queue",
        str(paths["safe_queue"]),
        "--policy",
        str(paths["policy"]),
        "--out",
        str(out),
        "--summary-out",
        str(summary_out),
        "--max-items",
        "10",
        "--seed",
        "42",
    ]

    result = subprocess.run(command, check=True, capture_output=True, text=True)

    assert "Controlled simulation queue written" in result.stdout
    assert out.exists()
    assert summary_out.exists()
    decoded = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert decoded[0]["auto_submit_allowed"] is False


def test_tool_has_no_api_submission_or_db_imports():
    source = Path("generation_two/tools/build_controlled_simulation_queue.py").read_text(encoding="utf-8")

    forbidden_imports = [
        "import requests",
        "import sqlite3",
        "backtest_storage",
        "simulator_tester",
    ]
    for token in forbidden_imports:
        assert token not in source
