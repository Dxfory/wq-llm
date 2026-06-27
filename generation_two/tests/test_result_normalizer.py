from generation_two.core.result_normalizer import NormalizerDefaults, normalize_result_row


FIXED_TIME = "2026-05-21T00:00:00Z"


def _base_row(**overrides):
    row = {
        "queue_id": "queue_001",
        "candidate_id": "cand_001",
        "alpha_id": "alpha_001",
        "expression": "rank(ts_zscore(anl10_cpsnormal_increase_fy1, 50))",
        "settings": {
            "region": "USA",
            "universe": "TOP3000",
            "delay": 1,
            "neutralization": "SUBINDUSTRY",
            "decay": 4,
            "truncation": 0.08,
            "pasteurization": "ON",
            "nanHandling": "OFF",
            "unitHandling": "VERIFY",
            "language": "FASTEXPR",
            "instrumentType": "EQUITY",
        },
        "simulation_status": "completed",
        "sharpe": 1.8,
        "fitness": 1.1,
        "returns": 0.12,
        "turnover": 0.28,
        "drawdown": 0.04,
        "margin": 0.0012,
        "checks": [{"name": "Sharpe", "result": "PASS"}],
    }
    row.update(overrides)
    return row


def _normalize(row):
    return normalize_result_row(row, "fixture.jsonl", NormalizerDefaults(imported_at=FIXED_TIME))


def test_success_result_with_alpha_id():
    record = _normalize(_base_row())
    assert record["normalized_status"] == "success"
    assert record["alpha_id"] == "alpha_001"
    assert record["raw_payload"]["queue_id"] == "queue_001"
    assert record["sharpe"] == 1.8


def test_dry_run_classified_and_non_punishable():
    record = _normalize(_base_row(alpha_id="", simulation_status="dry_run_planned", raw_result_summary={"mode": "dry_run"}))
    assert record["normalized_status"] == "dry_run"
    assert record["is_punishable_template_failure"] is False
    assert record["sharpe"] is None


def test_timeout_classified_and_zero_metrics_cleared():
    record = _normalize(
        _base_row(
            alpha_id="",
            simulation_status="timeout",
            error_message="simulation_stale_timeout",
            sharpe=0,
            fitness=0,
        )
    )
    assert record["normalized_status"] == "timeout"
    assert record["is_punishable_template_failure"] is False
    assert record["sharpe"] is None
    assert record["fitness"] is None


def test_rate_limit_classified_correctly():
    record = _normalize(_base_row(alpha_id="", simulation_status="failed", error_message="CONCURRENT_SIMULATION_LIMIT_EXCEEDED", last_http_status=429))
    assert record["normalized_status"] == "rate_limited"
    assert record["is_punishable_template_failure"] is False


def test_fastexpr_error_classified_correctly():
    record = _normalize(_base_row(alpha_id="", simulation_status="failed", error_message="FASTEXPR compile error: invalid operator"))
    assert record["normalized_status"] == "fastexpr_error"
    assert record["is_punishable_template_failure"] is True


def test_syntax_error_classified_correctly():
    record = _normalize(_base_row(alpha_id="", expression="rank(OPERATOR1(field_a))", simulation_status="failed"))
    assert record["normalized_status"] == "syntax_error"
    assert record["is_punishable_template_failure"] is True


def test_is_period_mismatch_classified_correctly():
    record = _normalize(_base_row(error_message="IS period mismatch detected"))
    assert record["normalized_status"] == "is_period_mismatch"


def test_missing_metrics_handled_safely():
    row = _base_row()
    for key in ("sharpe", "fitness", "returns", "turnover", "drawdown", "margin"):
        row.pop(key)
    record = _normalize(row)
    assert record["normalized_status"] == "success"
    assert record["sharpe"] is None
    assert record["fitness"] is None
    assert "missing_sharpe" in record["normalization_warnings"]


def test_completed_missing_alpha_id_is_not_success():
    record = _normalize(_base_row(alpha_id=""))
    assert record["normalized_status"] == "api_error"


def test_critical_check_fail_classified():
    record = _normalize(_base_row(checks=[{"name": "Weight concentration", "result": "FAIL"}]))
    assert record["normalized_status"] == "critical_check_fail"


def test_warning_only_and_pending_correlation():
    warning = _normalize(_base_row(checks=[{"name": "Weight concentration", "result": "WARNING"}]))
    pending = _normalize(_base_row(checks=[{"name": "Self correlation", "result": "PENDING"}]))
    assert warning["normalized_status"] == "warning_only"
    assert pending["normalized_status"] == "pending_correlation"


def test_raw_payload_preserved():
    row = _base_row(extra_debug={"a": 1})
    record = _normalize(row)
    assert record["raw_payload"]["extra_debug"] == {"a": 1}
