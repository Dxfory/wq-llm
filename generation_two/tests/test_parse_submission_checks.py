import json
import os
import sqlite3
import subprocess
import sys
import time

from generation_two.tools.parse_submission_checks import parse_feedback, write_jsonl


def _make_db(path, schema=None, rows=()):
    conn = sqlite3.connect(path)
    if schema:
        conn.execute(schema)
    if rows:
        placeholders = ", ".join("?" for _ in rows[0])
        conn.executemany(f"INSERT INTO backtest_results VALUES ({placeholders})", rows)
    conn.commit()
    conn.close()


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_handles_missing_db(tmp_path):
    result = parse_feedback(tmp_path / "missing.db")

    assert result["missing_db"] is True
    assert result["database_rows_scanned"] == 0
    assert result["feedback_records_written"] == 0


def test_handles_empty_db(tmp_path):
    db_path = tmp_path / "empty.db"
    _make_db(db_path)

    result = parse_feedback(db_path)

    assert result["missing_table"] is True
    assert result["feedback_records"] == []


def test_handles_missing_optional_columns(tmp_path):
    db_path = tmp_path / "partial.db"
    _make_db(
        db_path,
        "CREATE TABLE backtest_results (id INTEGER, alpha_id TEXT, error_message TEXT)",
        [(1, "a1", "LOW_SHARPE")],
    )

    result = parse_feedback(db_path)

    assert result["database_rows_scanned"] == 1
    assert result["feedback_records"][0]["failure_label"] == "low_sharpe"


def test_handles_malformed_json_raw_data(tmp_path):
    db_path = tmp_path / "raw.db"
    _make_db(
        db_path,
        "CREATE TABLE backtest_results (id INTEGER, alpha_id TEXT, raw_data TEXT, error_message TEXT)",
        [(1, "a1", "{not-json", "LOW_FITNESS")],
    )

    result = parse_feedback(db_path)

    assert result["malformed_raw_data_count"] == 1
    assert result["feedback_records"][0]["failure_label"] == "low_fitness"


def test_reads_messages_from_raw_data_checks(tmp_path):
    db_path = tmp_path / "checks.db"
    raw = json.dumps({"submission_checks": [{"name": "HIGH_PRODUCTION_CORRELATION", "result": "FAIL"}]})
    _make_db(
        db_path,
        "CREATE TABLE backtest_results (id INTEGER, alpha_id TEXT, raw_data TEXT)",
        [(1, "a1", raw)],
    )

    result = parse_feedback(db_path)

    assert result["feedback_records"][0]["failure_label"] == "high_production_correlation"


def test_pass_pending_and_unknown_structured_checks_are_ignored(tmp_path):
    db_path = tmp_path / "passes.db"
    raw = json.dumps(
        {
            "checks": [
                {"name": "LOW_SUB_UNIVERSE_SHARPE", "result": "PASS"},
                {"name": "LOW_TURNOVER", "result": "PASS"},
                {"name": "HIGH_TURNOVER", "result": "PASS"},
                {"name": "SELF_CORRELATION", "result": "PENDING"},
                {"name": "LOW_SHARPE", "result": "UNKNOWN"},
            ]
        }
    )
    _make_db(
        db_path,
        "CREATE TABLE backtest_results (id INTEGER, raw_data TEXT)",
        [(1, raw)],
    )

    result = parse_feedback(db_path)

    assert result["feedback_records_written"] == 0


def test_mixed_structured_checks_only_emit_fail_and_warning(tmp_path):
    db_path = tmp_path / "mixed.db"
    raw = json.dumps(
        [
            {"name": "LOW_SHARPE", "result": "FAIL"},
            {"name": "LOW_FITNESS", "result": "FAIL"},
            {"name": "LOW_TURNOVER", "result": "PASS"},
            {"name": "HIGH_TURNOVER", "result": "PASS"},
            {"name": "LOW_SUB_UNIVERSE_SHARPE", "result": "PASS"},
            {"name": "SELF_CORRELATION", "result": "PENDING"},
            {"name": "HIGH_PRODUCTION_CORRELATION", "result": "WARNING"},
            {"name": "CONCENTRATED_WEIGHT", "result": "FAIL"},
        ]
    )
    _make_db(
        db_path,
        "CREATE TABLE backtest_results (id INTEGER, raw_data TEXT)",
        [(1, raw)],
    )

    result = parse_feedback(db_path)
    records = result["feedback_records"]

    assert [record["failure_label"] for record in records] == [
        "low_sharpe",
        "low_fitness",
        "high_production_correlation",
        "weight_concentration",
    ]
    assert records[2]["severity"] == "warning"
    assert all("result=" in record["raw_message"] for record in records)


def test_json_string_checks_are_not_classified_by_substring_first(tmp_path):
    db_path = tmp_path / "json_message.db"
    checks = json.dumps(
        [
            {"name": "LOW_TURNOVER", "result": "PASS"},
            {"name": "HIGH_TURNOVER", "result": "PASS"},
            {"name": "CONCENTRATED_WEIGHT", "result": "FAIL"},
        ]
    )
    _make_db(
        db_path,
        "CREATE TABLE backtest_results (id INTEGER, error_message TEXT)",
        [(1, checks)],
    )

    result = parse_feedback(db_path)

    assert result["label_distribution"] == {"weight_concentration": 1}


def test_error_message_text_still_works_without_structured_checks(tmp_path):
    db_path = tmp_path / "text_error.db"
    _make_db(
        db_path,
        "CREATE TABLE backtest_results (id INTEGER, success INTEGER, error_message TEXT)",
        [(1, 0, "runtime timeout after failed to submit")],
    )

    result = parse_feedback(db_path)

    assert result["feedback_records"][0]["failure_label"] == "runtime_timeout"


def test_log_file_parsing(tmp_path):
    db_path = tmp_path / "missing.db"
    log = tmp_path / "run.log"
    log.write_text("failed to submit\nCONCURRENT_SIMULATION_LIMIT_EXCEEDED\n", encoding="utf-8")

    result = parse_feedback(db_path, log_file=log)

    assert result["missing_db"] is True
    assert result["log_lines_scanned"] == 2
    assert result["label_distribution"]["submit_failed"] == 1
    assert result["label_distribution"]["concurrent_simulation_limit"] == 1


def test_since_id_and_limit(tmp_path):
    db_path = tmp_path / "since.db"
    _make_db(
        db_path,
        "CREATE TABLE backtest_results (id INTEGER, error_message TEXT)",
        [(1, "LOW_SHARPE"), (2, "LOW_FITNESS"), (3, "runtime timeout")],
    )

    result = parse_feedback(db_path, since_id=1, limit=1)

    assert result["database_rows_scanned"] == 1
    assert result["feedback_records"][0]["failure_label"] == "runtime_timeout"


def test_include_success_false_by_default(tmp_path):
    db_path = tmp_path / "success.db"
    _make_db(
        db_path,
        "CREATE TABLE backtest_results (id INTEGER, success INTEGER, sharpe REAL)",
        [(1, 1, 1.2)],
    )

    result = parse_feedback(db_path)

    assert result["feedback_records_written"] == 0


def test_writes_valid_jsonl(tmp_path):
    out = tmp_path / "failure_feedback.jsonl"
    records = [{"failure_label": "low_sharpe", "raw_message": "LOW_SHARPE"}]

    write_jsonl(out, records)

    assert _read_jsonl(out) == records
    assert not (tmp_path / "failure_feedback.jsonl.tmp").exists()


def test_cli_writes_feedback_jsonl(tmp_path):
    db_path = tmp_path / "cli.db"
    out = tmp_path / "failure_feedback.jsonl"
    _make_db(
        db_path,
        "CREATE TABLE backtest_results (id INTEGER, alpha_id TEXT, template TEXT, error_message TEXT)",
        [(1, "a1", "rank(x)", "unknown operator")],
    )

    result = subprocess.run(
        [
            sys.executable,
            "generation_two/tools/parse_submission_checks.py",
            "--db",
            str(db_path),
            "--out",
            str(out),
            "--limit",
            "10",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "Feedback records written: 1" in result.stdout
    assert _read_jsonl(out)[0]["failure_label"] == "unknown_operator"


def test_does_not_modify_db(tmp_path):
    db_path = tmp_path / "readonly.db"
    _make_db(
        db_path,
        "CREATE TABLE backtest_results (id INTEGER, error_message TEXT)",
        [(1, "LOW_SHARPE")],
    )
    before = os.stat(db_path)
    time.sleep(0.01)

    result = parse_feedback(db_path)

    after = os.stat(db_path)
    assert result["feedback_records_written"] == 1
    assert after.st_size == before.st_size
    assert after.st_mtime_ns == before.st_mtime_ns
