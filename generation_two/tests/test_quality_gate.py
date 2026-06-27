import json
from collections import Counter
from pathlib import Path

from generation_two.core.quality_gate import QualityGateConfig, compute_quality_score, evaluate_quality_gate
from generation_two.tools.run_quality_gate import main, run_quality_gate


SYNTHETIC_FIXTURE = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "quality_gate_synthetic"
    / "synthetic_normalized_results.jsonl"
)


def _record(**overrides):
    row = {
        "schema_version": "2.0",
        "result_id": "res_001",
        "candidate_hash": "candh_001",
        "expression_hash": "expr_001",
        "family_hash": "family_001",
        "alpha_id": "alpha_001",
        "expression": "rank(ts_zscore(field_a,20))",
        "normalized_status": "success",
        "sharpe": 1.8,
        "fitness": 1.2,
        "returns": 0.12,
        "turnover": 0.25,
        "drawdown": 0.04,
        "margin": 0.0012,
        "checks": {"pass": ["Sharpe"], "fail": [], "warning": [], "pending": [], "error": [], "raw": []},
        "warnings": [],
        "imported_at": "2026-05-21T00:00:00Z",
    }
    row.update(overrides)
    return row


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _read_synthetic_fixture():
    return _read_jsonl(SYNTHETIC_FIXTURE)


def test_success_with_alpha_id_and_good_metrics_passes_submit_review():
    decision = evaluate_quality_gate(_record())
    assert decision["gate_decision"] == "submit_review"
    assert decision["hard_gate_passed"] is True
    assert decision["quality_score"] >= 0.60
    assert decision["submit_alpha_allowed"] is False


def test_success_with_alpha_id_missing_metrics_is_retry_not_submit_review():
    decision = evaluate_quality_gate(_record(sharpe=None, fitness=None, returns=None, turnover=None))
    assert decision["gate_decision"] == "insufficient_data"
    assert decision["gate_reason"] == "missing_required_metric"
    assert decision["is_template_failure"] is False
    assert decision["is_retryable_lifecycle_failure"] is False
    assert decision["hard_gate_passed"] is False


def test_completed_missing_metrics_status_is_retry_or_ignore():
    decision = evaluate_quality_gate(
        _record(normalized_status="completed_missing_metrics", alpha_id="alpha_001", sharpe=None, fitness=None)
    )
    assert decision["gate_decision"] == "retry_or_ignore"
    assert decision["gate_reason"] == "completed_missing_metrics"
    assert decision["is_template_failure"] is False


def test_success_missing_alpha_id_rejects():
    decision = evaluate_quality_gate(_record(alpha_id=""))
    assert decision["gate_decision"] == "quality_reject"
    assert decision["gate_reason"] == "missing_alpha_id"


def test_low_sharpe_rejects():
    decision = evaluate_quality_gate(_record(sharpe=1.0))
    assert decision["gate_decision"] == "quality_reject"
    assert decision["gate_reason"] == "low_sharpe"


def test_low_fitness_rejects():
    decision = evaluate_quality_gate(_record(fitness=0.8))
    assert decision["gate_decision"] == "quality_reject"
    assert decision["gate_reason"] == "low_fitness"


def test_turnover_below_min_rejects():
    decision = evaluate_quality_gate(_record(turnover=0.001))
    assert decision["gate_decision"] == "quality_reject"
    assert decision["gate_reason"] == "turnover_below_min"


def test_turnover_above_max_rejects():
    decision = evaluate_quality_gate(_record(turnover=0.9))
    assert decision["gate_decision"] == "quality_reject"
    assert decision["gate_reason"] == "turnover_above_max"


def test_critical_fail_rejects():
    decision = evaluate_quality_gate(
        _record(checks={"pass": [], "fail": ["Weight concentration"], "warning": [], "pending": [], "error": [], "raw": []})
    )
    assert decision["gate_decision"] == "quality_reject"
    assert decision["gate_reason"] == "critical_check_fail"
    assert decision["is_template_failure"] is True


def test_is_period_mismatch_rejects_but_not_template_failure():
    decision = evaluate_quality_gate(_record(normalized_status="is_period_mismatch"))
    assert decision["gate_decision"] == "quality_reject"
    assert decision["gate_reason"] == "is_period_mismatch"
    assert decision["is_template_failure"] is False


def test_timeout_retry_or_ignore_not_template_failure():
    decision = evaluate_quality_gate(_record(normalized_status="timeout", alpha_id=None, sharpe=None, fitness=None))
    assert decision["gate_decision"] == "retry_or_ignore"
    assert decision["is_template_failure"] is False
    assert decision["is_retryable_lifecycle_failure"] is True


def test_rate_limited_retry_or_ignore_not_template_failure():
    decision = evaluate_quality_gate(_record(normalized_status="rate_limited", alpha_id=None))
    assert decision["gate_decision"] == "retry_or_ignore"
    assert decision["is_template_failure"] is False


def test_platform_error_retry_or_ignore_not_template_failure():
    decision = evaluate_quality_gate(_record(normalized_status="platform_error", alpha_id=None))
    assert decision["gate_decision"] == "retry_or_ignore"
    assert decision["is_template_failure"] is False


def test_api_error_retry_or_ignore_not_template_failure():
    decision = evaluate_quality_gate(_record(normalized_status="api_error", alpha_id=None))
    assert decision["gate_decision"] == "retry_or_ignore"
    assert decision["is_template_failure"] is False


def test_api_submit_hard_timeout_retry_or_ignore_not_template_failure():
    decision = evaluate_quality_gate(_record(normalized_status="api_submit_hard_timeout", alpha_id=None, sharpe=None, fitness=None))
    assert decision["gate_decision"] == "retry_or_ignore"
    assert decision["gate_reason"] == "api_submit_hard_timeout"
    assert decision["is_template_failure"] is False
    assert decision["is_retryable_lifecycle_failure"] is True


def test_p5g_lifecycle_statuses_retry_or_ignore_not_template_failure():
    for status in [
        "submitted_pending_monitor",
        "still_running_with_progress_url",
        "pending_or_running_with_progress_url",
        "poll_later_pending",
        "poll_later_running",
        "poll_later_failed",
        "poll_later_error",
        "poll_once_failed",
        "poll_once_pending",
        "poll_once_running",
        "poll_once_incomplete",
        "poll_once_api_error",
        "poll_api_error",
        "lifecycle_error",
    ]:
        decision = evaluate_quality_gate(_record(normalized_status=status, alpha_id=None, sharpe=None, fitness=None))
        assert decision["gate_decision"] == "retry_or_ignore"
        assert decision["gate_reason"] == status
        assert decision["is_template_failure"] is False


def test_skipped_limit_is_insufficient_data_not_quality_reject():
    decision = evaluate_quality_gate(
        _record(normalized_status="skipped_limit", alpha_id=None, sharpe=None, fitness=None, error_message="max_submit_limit_reached")
    )
    assert decision["gate_decision"] == "insufficient_data"
    assert decision["gate_reason"] == "skipped_limit"
    assert decision["is_template_failure"] is False
    assert decision["is_retryable_lifecycle_failure"] is False


def test_non_submitted_limit_statuses_do_not_become_platform_error():
    for status in ["not_submitted_due_to_limit", "poll_only_no_progress_url", "not_selected_due_to_max_batch_size"]:
        decision = evaluate_quality_gate(_record(normalized_status=status, alpha_id=None, sharpe=None, fitness=None))
        assert decision["gate_decision"] == "insufficient_data"
        assert decision["gate_reason"] == status
        assert decision["is_template_failure"] is False
        assert decision["is_retryable_lifecycle_failure"] is False


def test_policy_blocked_statuses_retry_or_ignore_not_quality_reject():
    for status in [
        "blocked_by_retry_policy",
        "failed_without_retry_permission",
        "not_attempted_policy_blocked",
        "skipped_retry_failed_without_permission",
    ]:
        decision = evaluate_quality_gate(_record(normalized_status=status, alpha_id=None, sharpe=None, fitness=None))
        assert decision["gate_decision"] == "retry_or_ignore"
        assert decision["gate_reason"] == status
        assert decision["is_template_failure"] is False


def test_existing_success_skipped_with_metrics_is_retry_or_ignore_not_fresh_reject():
    decision = evaluate_quality_gate(
        _record(
            normalized_status="existing_success_skipped_with_metrics",
            sharpe=0.42,
            fitness=0.1,
            returns=0.0867,
            turnover=1.6506,
            drawdown=0.6818,
        )
    )

    assert decision["gate_decision"] == "retry_or_ignore"
    assert decision["gate_reason"] == "existing_success_skipped_with_metrics"
    assert decision["is_template_failure"] is False


def test_fastexpr_error_rejects_and_template_failure():
    decision = evaluate_quality_gate(_record(normalized_status="fastexpr_error", alpha_id=None))
    assert decision["gate_decision"] == "quality_reject"
    assert decision["is_template_failure"] is True


def test_syntax_error_rejects_and_template_failure():
    decision = evaluate_quality_gate(_record(normalized_status="syntax_error", alpha_id=None))
    assert decision["gate_decision"] == "quality_reject"
    assert decision["is_template_failure"] is True


def test_warning_only_with_good_metrics_passes_with_warning_penalty():
    clean_score, _ = compute_quality_score(_record())
    decision = evaluate_quality_gate(_record(normalized_status="warning_only", warnings=["Weight concentration"]))
    assert decision["gate_decision"] == "submit_review"
    assert decision["quality_score"] < clean_score
    assert "warning_penalty" in decision["score_components"]


def test_pending_correlation_with_good_metrics_passes_with_penalty():
    clean_score, _ = compute_quality_score(_record())
    decision = evaluate_quality_gate(_record(normalized_status="pending_correlation"))
    assert decision["gate_decision"] == "submit_review"
    assert decision["quality_score"] < clean_score
    assert "pending_correlation_penalty" in decision["score_components"]


def test_missing_optional_drawdown_margin_returns_does_not_reject():
    decision = evaluate_quality_gate(_record(drawdown=None, margin=None, returns=None))
    assert decision["gate_decision"] == "submit_review"


def test_missing_sharpe_fitness_on_success_rejects_as_missing_required_metric():
    decision = evaluate_quality_gate(_record(sharpe=None, fitness=None))
    assert decision["gate_decision"] == "insufficient_data"
    assert decision["gate_reason"] == "missing_required_metric"


def test_unknown_timeout_like_error_becomes_retry_or_ignore():
    decision = evaluate_quality_gate(
        _record(
            normalized_status="unknown",
            simulation_status="unknown",
            alpha_id=None,
            sharpe=None,
            fitness=None,
            error_message="polling timed out after max runtime",
        )
    )
    assert decision["gate_decision"] == "retry_or_ignore"
    assert decision["gate_reason"] == "timeout_like_unknown"
    assert decision["is_template_failure"] is False


def test_unknown_fastexpr_like_error_becomes_quality_reject():
    decision = evaluate_quality_gate(
        _record(
            normalized_status="unknown",
            simulation_status="failed",
            alpha_id=None,
            sharpe=None,
            fitness=None,
            error_message="FASTEXPR compile error invalid operator",
        )
    )
    assert decision["gate_decision"] == "quality_reject"
    assert decision["gate_reason"] == "fastexpr_error_like_unknown"
    assert decision["is_template_failure"] is True


def test_unknown_not_simulated_becomes_insufficient_data():
    decision = evaluate_quality_gate(
        _record(
            normalized_status="unknown",
            simulation_status="skipped_max_batch_size",
            alpha_id=None,
            sharpe=None,
            fitness=None,
            error_message="not_selected_due_to_max_batch_size",
        )
    )
    assert decision["gate_decision"] == "insufficient_data"
    assert decision["gate_reason"] == "not_simulated"
    assert decision["is_template_failure"] is False


def test_unknown_with_alpha_id_and_metrics_evaluates_normally():
    decision = evaluate_quality_gate(_record(normalized_status="unknown"))
    assert decision["gate_decision"] == "submit_review"
    assert decision["gate_reason"] == "passed_hard_gate_unknown_status"
    assert decision["quality_score"] is not None


def test_quality_score_is_deterministic():
    first = evaluate_quality_gate(_record())["quality_score"]
    second = evaluate_quality_gate(_record())["quality_score"]
    assert first == second


def test_synthetic_fixture_expected_quality_gate_decisions():
    rows = _read_synthetic_fixture()
    assert rows
    decisions = []
    for row in rows:
        first = evaluate_quality_gate(row)
        second = evaluate_quality_gate(row)
        decisions.append(first)
        assert first["gate_decision"] == row["expected_gate_decision"], row["case_id"]
        assert first["is_template_failure"] is row["expected_is_template_failure"], row["case_id"]
        assert first["hard_gate_passed"] is row["expected_hard_gate_passed"], row["case_id"]
        assert first["quality_score"] == second["quality_score"], row["case_id"]

    counts = Counter(row["gate_decision"] for row in decisions)
    assert counts["submit_review"] >= 5
    assert counts["quality_reject"] >= 8
    assert counts["retry_or_ignore"] >= 5
    assert counts["insufficient_data"] >= 2


def test_cli_dry_run_does_not_write_output_files(tmp_path, capsys):
    input_path = tmp_path / "normalized.jsonl"
    output_path = tmp_path / "quality.jsonl"
    review_path = tmp_path / "review.jsonl"
    rejected_path = tmp_path / "rejected.jsonl"
    report_path = tmp_path / "report.md"
    _write_jsonl(input_path, [_record()])

    code = main(
        [
            "--input-path",
            str(input_path),
            "--output-path",
            str(output_path),
            "--review-pool-path",
            str(review_path),
            "--rejected-path",
            str(rejected_path),
            "--report-path",
            str(report_path),
            "--dry-run",
        ]
    )

    assert code == 0
    assert "Quality gate mode: dry-run" in capsys.readouterr().out
    assert not output_path.exists()
    assert not review_path.exists()
    assert not rejected_path.exists()
    assert not report_path.exists()


def test_synthetic_fixture_dry_run_writes_no_final_outputs(tmp_path):
    output_path = tmp_path / "quality.jsonl"
    review_path = tmp_path / "review.jsonl"
    rejected_path = tmp_path / "rejected.jsonl"
    report_path = tmp_path / "report.md"

    result = run_quality_gate(
        input_path=SYNTHETIC_FIXTURE,
        output_path=output_path,
        review_pool_path=review_path,
        rejected_path=rejected_path,
        report_path=report_path,
        dry_run=True,
    )

    assert result["summary"]["total_input_records"] == len(_read_synthetic_fixture())
    assert not output_path.exists()
    assert not review_path.exists()
    assert not rejected_path.exists()
    assert not report_path.exists()
    assert output_path.parent == tmp_path


def test_cli_real_run_writes_all_expected_sidecar_files(tmp_path):
    input_path = tmp_path / "normalized.jsonl"
    output_path = tmp_path / "quality.jsonl"
    review_path = tmp_path / "review.jsonl"
    rejected_path = tmp_path / "rejected.jsonl"
    report_path = tmp_path / "report.md"
    _write_jsonl(
        input_path,
        [
            _record(result_id="res_good", candidate_hash="candh_good"),
            _record(result_id="res_bad", candidate_hash="candh_bad", sharpe=0.4),
            _record(result_id="res_timeout", candidate_hash="candh_timeout", normalized_status="timeout", alpha_id=None),
        ],
    )

    result = run_quality_gate(
        input_path=input_path,
        output_path=output_path,
        review_pool_path=review_path,
        rejected_path=rejected_path,
        report_path=report_path,
    )

    assert result["summary"]["total_input_records"] == 3
    assert output_path.exists()
    assert review_path.exists()
    assert rejected_path.exists()
    assert report_path.exists()
    assert len(_read_jsonl(output_path)) == 3
    assert len(_read_jsonl(review_path)) == 1
    assert len(_read_jsonl(rejected_path)) == 1


def test_thresholds_are_configurable():
    strict = QualityGateConfig(min_sharpe=2.0, min_fitness=1.5)
    loose = QualityGateConfig(min_sharpe=0.5, min_fitness=0.5)
    assert evaluate_quality_gate(_record(), strict)["gate_decision"] == "quality_reject"
    assert evaluate_quality_gate(_record(), loose)["gate_decision"] == "submit_review"
