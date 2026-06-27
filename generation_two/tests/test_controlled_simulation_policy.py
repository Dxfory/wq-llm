import json
from pathlib import Path
import subprocess
import sys

from generation_two.tools.build_controlled_simulation_policy import (
    HARD_BLOCKS,
    build_controlled_simulation_policy,
    render_markdown_summary,
    safe_read_json,
    write_json,
    write_text,
)


def _write_json(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_policy_has_required_controlled_simulation_fields(tmp_path):
    generation_policy = tmp_path / "generation_policy.json"
    research_report = tmp_path / "research_state_report.json"
    _write_json(generation_policy, {"policy_status": "conservative_candidate"})
    _write_json(research_report, {"blocking_issues": ["keep sidecar-only"]})

    policy = build_controlled_simulation_policy(
        generation_policy_path=generation_policy,
        research_report_path=research_report,
        seed=42,
    )

    assert policy["generated_at"] == "1970-01-01T00:00:00+00:00"
    assert policy["policy_status"] == "controlled_simulation"
    assert policy["delay_generation_integration"] is True
    assert policy["auto_simulate_allowed"] is True
    assert policy["auto_submit_allowed"] is False
    assert policy["manual_review_required_before_submit"] is True
    assert policy["max_concurrent_simulations"] == 2
    assert policy["max_batch_size"] == 10
    assert policy["max_daily_simulations"] == 20
    assert policy["cooldown_seconds_between_runs"] == 20
    assert policy["stop_on_error_count"] == 3
    assert policy["stop_on_invalid_field"] is True
    assert policy["stop_on_rate_limit"] is True
    assert policy["do_not_enable_step12"] is True


def test_policy_contains_all_hard_blocks(tmp_path):
    generation_policy = tmp_path / "generation_policy.json"
    research_report = tmp_path / "research_state_report.json"
    _write_json(generation_policy, {})
    _write_json(research_report, {})

    policy = build_controlled_simulation_policy(
        generation_policy_path=generation_policy,
        research_report_path=research_report,
        seed=42,
    )

    for item in HARD_BLOCKS:
        assert item in policy["hard_blocks"]
    assert "self_corr" in policy["hard_blocks"]
    assert "placeholders" in policy["hard_blocks"]
    assert "malformed expressions" in policy["hard_blocks"]


def test_missing_inputs_are_warnings_not_crashes(tmp_path):
    policy = build_controlled_simulation_policy(
        generation_policy_path=tmp_path / "missing_generation_policy.json",
        research_report_path=tmp_path / "missing_report.json",
        seed=42,
    )

    assert policy["source_inputs"]["generation_policy"]["status"] == "missing"
    assert policy["source_inputs"]["research_report"]["status"] == "missing"
    assert policy["policy_status"] == "controlled_simulation"
    assert any("generation_policy is missing" in warning for warning in policy["risk_warnings"])


def test_malformed_json_handled_safely(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{bad", encoding="utf-8")

    payload, status = safe_read_json(path)

    assert payload is None
    assert status["status"] == "malformed"
    assert "error" in status


def test_summary_markdown_contains_limits_and_submit_block(tmp_path):
    generation_policy = tmp_path / "generation_policy.json"
    research_report = tmp_path / "research_state_report.json"
    _write_json(generation_policy, {})
    _write_json(research_report, {})

    policy = build_controlled_simulation_policy(
        generation_policy_path=generation_policy,
        research_report_path=research_report,
        seed=42,
    )
    markdown = render_markdown_summary(policy)

    assert "# Controlled Simulation Policy" in markdown
    assert "policy_status: controlled_simulation" in markdown
    assert "max_concurrent_simulations: 2" in markdown
    assert "auto_submit_allowed: false" in markdown


def test_cli_writes_policy_and_summary(tmp_path):
    generation_policy = tmp_path / "generation_policy.json"
    research_report = tmp_path / "research_state_report.json"
    out = tmp_path / "controlled_simulation_policy.json"
    summary_out = tmp_path / "controlled_simulation_policy_summary.md"
    _write_json(generation_policy, {})
    _write_json(research_report, {})
    command = [
        sys.executable,
        "generation_two/tools/build_controlled_simulation_policy.py",
        "--generation-policy",
        str(generation_policy),
        "--research-report",
        str(research_report),
        "--out",
        str(out),
        "--summary-out",
        str(summary_out),
        "--seed",
        "42",
    ]

    result = subprocess.run(command, check=True, capture_output=True, text=True)

    assert "Controlled simulation policy written" in result.stdout
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["policy_status"] == "controlled_simulation"
    assert payload["auto_submit_allowed"] is False
    assert summary_out.exists()


def test_write_helpers_emit_files(tmp_path):
    json_path = tmp_path / "policy.json"
    text_path = tmp_path / "summary.md"

    write_json(json_path, {"policy_status": "controlled_simulation"})
    write_text(text_path, "# Summary\n")

    assert json.loads(json_path.read_text(encoding="utf-8"))["policy_status"] == "controlled_simulation"
    assert text_path.read_text(encoding="utf-8") == "# Summary\n"


def test_tool_has_no_api_simulation_or_db_imports():
    source = Path("generation_two/tools/build_controlled_simulation_policy.py").read_text(encoding="utf-8")

    forbidden_imports = [
        "import requests",
        "import sqlite3",
        "backtest_storage",
        "simulator_tester",
    ]
    for token in forbidden_imports:
        assert token not in source
