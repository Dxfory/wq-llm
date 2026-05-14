import json

from generation_two.core.feedback_classifier import (
    classify_message,
    extract_feedback_messages,
    feedback_for_message,
    feedback_records_from_row,
)


def test_classifies_low_sharpe():
    assert classify_message("LOW_SHARPE") == "low_sharpe"


def test_classifies_low_fitness():
    assert classify_message("LOW_FITNESS") == "low_fitness"


def test_classifies_high_self_correlation():
    assert classify_message("HIGH_SELF_CORRELATION") == "high_self_correlation"


def test_classifies_high_production_correlation():
    assert classify_message("HIGH_PROD_CORRELATION") == "high_production_correlation"
    assert classify_message("HIGH_PRODUCTION_CORRELATION") == "high_production_correlation"


def test_classifies_high_turnover():
    assert classify_message("TURNOVER above cutoff") == "high_turnover"


def test_classifies_low_subuniverse():
    assert classify_message("SUB_UNIVERSE too low") == "low_subuniverse"
    assert classify_message("SUBUNIVERSE failed") == "low_subuniverse"


def test_classifies_runtime_timeout():
    assert classify_message("simulation_runtime_timeout") == "runtime_timeout"
    assert classify_message("runtime timeout") == "runtime_timeout"


def test_classifies_failed_submit():
    assert classify_message("failed to submit") == "submit_failed"
    assert classify_message("Max retries exceeded") == "submit_failed"


def test_classifies_concurrent_limit():
    assert classify_message("CONCURRENT_SIMULATION_LIMIT_EXCEEDED") == "concurrent_simulation_limit"


def test_classifies_rate_limit():
    assert classify_message("429 Too Many Requests") == "api_rate_limit"


def test_classifies_unknown_operator():
    assert classify_message("unknown operator ts_foo") == "unknown_operator"


def test_classifies_placeholder_unreplaced():
    assert classify_message("unreplaced placeholder DATA_FIELD") == "placeholder_unreplaced"


def test_classifies_malformed_expression():
    assert classify_message("malformed unary call") == "malformed_expression"
    assert classify_message("malformed binary call") == "malformed_expression"


def test_classifies_event_field_rejected():
    assert classify_message("event input field rejected") == "event_field_rejected"


def test_handles_unknown_messages():
    assert classify_message("some new platform message") == "unknown"


def test_feedback_record_contains_fix_and_severity():
    record = feedback_for_message(
        "LOW_SHARPE",
        source_row={"id": 7, "alpha_id": "a1", "template": "rank(x)", "success": 0, "sharpe": -0.1},
    )

    assert record["source_row_id"] == 7
    assert record["alpha_id"] == "a1"
    assert record["expression"] == "rank(x)"
    assert record["success"] is False
    assert record["failure_label"] == "low_sharpe"
    assert record["severity"] == "warning"
    assert "change field family" in record["recommended_fix"]


def test_extracts_nested_raw_data_messages():
    row = {
        "success": 0,
        "raw_data": json.dumps(
            {
                "checks": [
                    {"name": "LOW_FITNESS", "result": "FAIL"},
                    {"name": "HIGH_SELF_CORRELATION", "result": "ERROR"},
                ]
            }
        ),
    }

    messages = extract_feedback_messages(row)

    assert "LOW_FITNESS result=FAIL" in messages
    assert "HIGH_SELF_CORRELATION result=ERROR" in messages


def test_feedback_records_from_metrics_when_no_text():
    records = feedback_records_from_row({"id": 1, "success": 0, "sharpe": -0.4, "fitness": -0.1})

    assert {record["failure_label"] for record in records} == {"low_sharpe", "low_fitness"}


def test_success_rows_skipped_by_default_without_messages():
    assert feedback_records_from_row({"id": 1, "success": 1, "sharpe": 1.0}) == []


def test_pass_and_pending_structured_checks_are_ignored():
    row = {
        "raw_data": json.dumps(
            {
                "checks": [
                    {"name": "LOW_TURNOVER", "result": "PASS"},
                    {"name": "HIGH_TURNOVER", "result": "PASS"},
                    {"name": "LOW_SUB_UNIVERSE_SHARPE", "result": "PASS"},
                    {"name": "SELF_CORRELATION", "result": "PENDING"},
                ]
            }
        )
    }

    assert feedback_records_from_row(row) == []


def test_fail_structured_checks_are_emitted():
    row = {"raw_data": json.dumps({"checks": [{"name": "LOW_SHARPE", "result": "FAIL"}]})}

    records = feedback_records_from_row(row)

    assert [record["failure_label"] for record in records] == ["low_sharpe"]
    assert records[0]["severity"] == "warning"
    assert "result=FAIL" in records[0]["raw_message"]


def test_warning_structured_checks_emit_warning_severity():
    row = {"checks": json.dumps([{"name": "HIGH_PRODUCTION_CORRELATION", "result": "WARNING"}])}

    records = feedback_records_from_row(row)

    assert [record["failure_label"] for record in records] == ["high_production_correlation"]
    assert records[0]["severity"] == "warning"
    assert "different data family" in records[0]["recommended_fix"]


def test_mixed_structured_checks_only_emit_failed_or_warning_labels():
    row = {
        "raw_data": json.dumps(
            [
                {"name": "LOW_SHARPE", "result": "FAIL"},
                {"name": "LOW_FITNESS", "result": "FAIL"},
                {"name": "LOW_TURNOVER", "result": "PASS"},
                {"name": "HIGH_TURNOVER", "result": "PASS"},
                {"name": "LOW_SUB_UNIVERSE_SHARPE", "result": "PASS"},
                {"name": "SELF_CORRELATION", "result": "PENDING"},
                {"name": "CONCENTRATED_WEIGHT", "result": "FAIL"},
            ]
        )
    }

    labels = [record["failure_label"] for record in feedback_records_from_row(row)]

    assert labels == ["low_sharpe", "low_fitness", "weight_concentration"]


def test_raw_json_checks_are_structured_before_substring_classification():
    raw_json = json.dumps(
        [
            {"name": "HIGH_TURNOVER", "result": "PASS"},
            {"name": "LOW_SUB_UNIVERSE_SHARPE", "result": "PASS"},
            {"name": "CONCENTRATED_WEIGHT", "result": "FAIL"},
        ]
    )

    labels = [record["failure_label"] for record in feedback_records_from_row({"error_message": raw_json})]

    assert labels == ["weight_concentration"]


def test_missing_result_check_requires_failure_context():
    assert feedback_records_from_row({"checks": json.dumps([{"name": "LOW_SHARPE"}])}) == []

    records = feedback_records_from_row({"success": 0, "checks": json.dumps([{"name": "LOW_SHARPE"}])})

    assert [record["failure_label"] for record in records] == ["low_sharpe"]
