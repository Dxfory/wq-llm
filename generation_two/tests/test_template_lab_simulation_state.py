import json
from pathlib import Path

from generation_two.core.template_lab_simulation_state import (
    STATE_COMPLETED_SUCCESS,
    STATE_FAILED_WITHOUT_PROGRESS_URL,
    STATE_NOT_SIMULATED,
    STATE_PENDING_RUNNING_WITH_PROGRESS_URL,
    STATE_RUNTIME_TIMEOUT_WITH_PROGRESS_URL,
    STATE_SKIPPED_MAX_BATCH,
    SimulationStateRecord,
    build_simulation_state_index,
    classify_existing_state,
    load_existing_simulation_results,
    merge_state_records,
    should_resume_queue_row,
    should_skip_queue_row,
    state_record_from_result,
    unique_state_records,
    write_simulation_state,
)


NOW = "2026-05-21T00:00:00+00:00"


def _queue(**overrides):
    row = {
        "queue_id": "template_lab_queue_000001",
        "candidate_id": "tlab_candidate_001",
        "template_id": "tpl_seed_price_volume_001",
        "expression": "rank(ts_mean(close,10))",
        "settings": {
            "region": "USA",
            "universe": "TOP3000",
            "delay": 1,
            "neutralization": "SECTOR",
            "decay": 4,
            "truncation": 0.05,
            "pasteurization": "On",
            "language": "Fast Expression",
            "instrument_type": "Equity",
        },
    }
    row.update(overrides)
    return row


def _result(**overrides):
    row = {
        **_queue(),
        "simulation_status": "simulation_succeeded",
        "alpha_id": "alpha_001",
        "simulation_url": "https://progress.test/1",
        "sharpe": 1.0,
        "fitness": 0.5,
        "returns": 0.03,
        "turnover": 0.2,
        "drawdown": 0.04,
        "error_message": "",
        "raw_result_summary": {"success": True},
    }
    row.update(overrides)
    return row


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_completed_success_causes_skip_existing():
    state = state_record_from_result(_result(), seen_at_utc=NOW)
    index = build_simulation_state_index([state])

    assert classify_existing_state(_queue(), index) == STATE_COMPLETED_SUCCESS
    assert should_skip_queue_row(_queue(), index, skip_existing_success=True) is True
    assert should_resume_queue_row(_queue(), index) is False


def test_skipped_existing_success_state_is_completed_success_not_failure():
    row = _result(
        simulation_status="skipped_existing_success",
        alpha_id="alpha_001",
        error_message="existing_completed_success_with_alpha_id",
        raw_result_summary={"state_classification": STATE_COMPLETED_SUCCESS, "source_file": "prior.jsonl"},
    )
    state = state_record_from_result(row, seen_at_utc=NOW)

    assert state.state_classification == STATE_COMPLETED_SUCCESS
    assert state.error_message == "existing_completed_success_with_alpha_id"
    assert should_skip_queue_row(_queue(), state, skip_existing_success=True) is True


def test_skipped_max_batch_size_does_not_cause_permanent_skip():
    row = _result(
        simulation_status="skipped_max_batch_size",
        alpha_id="",
        simulation_url="",
        error_message="not_selected_due_to_max_batch_size",
        raw_result_summary={"max_batch_size": 3},
    )
    state = state_record_from_result(row, seen_at_utc=NOW)
    index = build_simulation_state_index([state])

    assert state.state_classification == STATE_SKIPPED_MAX_BATCH
    assert should_skip_queue_row(_queue(), index) is False
    assert should_resume_queue_row(_queue(), index) is False


def test_timeout_with_progress_url_becomes_resume_candidate():
    row = _result(
        simulation_status="simulation_failed",
        alpha_id="",
        simulation_url="https://progress.test/timeout",
        error_message="simulation_runtime_timeout; last_http_status=200",
        raw_result_summary={
            "success": False,
            "error_classification": "simulation_runtime_timeout",
            "progress_url": "https://progress.test/timeout",
            "stale_progress_warning": True,
        },
    )
    state = state_record_from_result(row, seen_at_utc=NOW)
    index = build_simulation_state_index([state])

    assert state.state_classification == STATE_RUNTIME_TIMEOUT_WITH_PROGRESS_URL
    assert should_skip_queue_row(_queue(), index) is False
    assert should_resume_queue_row(_queue(), index, resume_existing=True) is True


def test_submitted_pending_monitor_becomes_resume_candidate():
    row = _result(
        simulation_status="submitted_pending_monitor",
        alpha_id="",
        simulation_url="https://progress.test/pending",
        error_type="submitted_pending_monitor",
        error_message="submitted_progress_url_checkpoint",
        raw_result_summary={"progress_url": "https://progress.test/pending", "retryable": True},
    )
    state = state_record_from_result(row, seen_at_utc=NOW)

    assert state.state_classification == STATE_PENDING_RUNNING_WITH_PROGRESS_URL
    assert state.should_resume_next is True
    assert state.retryable is True


def test_submit_checkpoint_progress_message_becomes_resume_candidate():
    state = state_record_from_result(
        _result(
            simulation_status="submitted_progress_url_checkpoint",
            alpha_id="",
            simulation_url="https://progress.test/checkpoint",
            error_message="submit_only_checkpointed_progress_url",
            raw_result_summary={"progress_url": "https://progress.test/checkpoint", "retryable": True},
        ),
        seen_at_utc=NOW,
    )

    assert state.state_classification == STATE_PENDING_RUNNING_WITH_PROGRESS_URL
    assert state.should_resume_next is True
    assert state.retryable is True


def test_existing_pending_progress_skip_row_remains_resume_candidate():
    state = state_record_from_result(
        _result(
            simulation_status="skipped_existing_pending_running_progress_url",
            alpha_id="",
            simulation_url="https://progress.test/existing",
            error_message="existing_progress_url_not_resubmitted_use_poll_only",
            raw_result_summary={"state_classification": STATE_PENDING_RUNNING_WITH_PROGRESS_URL, "retryable": True, "should_resume_next": True},
        ),
        seen_at_utc=NOW,
    )

    assert state.state_classification == STATE_PENDING_RUNNING_WITH_PROGRESS_URL
    assert should_resume_queue_row(_queue(), state, resume_existing=True) is True


def test_interrupted_with_progress_url_becomes_resume_candidate():
    row = _result(
        simulation_status="interrupted_with_progress_url",
        alpha_id="",
        simulation_url="https://progress.test/interrupted",
        error_type="user_interrupt_after_submit",
        error_message="keyboard_interrupt_after_progress_url",
        raw_result_summary={"progress_url": "https://progress.test/interrupted", "retryable": True},
    )
    state = state_record_from_result(row, seen_at_utc=NOW)

    assert state.state_classification == STATE_PENDING_RUNNING_WITH_PROGRESS_URL
    assert state.reason == "user_interrupt_after_submit"
    assert state.should_resume_next is True
    assert state.retryable is True


def test_p5g_lifecycle_progress_statuses_are_resume_candidates():
    for status in [
        "still_running_with_progress_url",
        "pending_or_running_with_progress_url",
        "poll_later_pending",
        "poll_later_running",
        "poll_once_pending",
        "poll_once_running",
        "poll_once_incomplete",
        "submit_only_checkpointed",
    ]:
        state = state_record_from_result(
            _result(
                simulation_status=status,
                alpha_id="",
                simulation_url=f"https://progress.test/{status}",
                error_type=status,
                error_message=status,
                raw_result_summary={"progress_url": f"https://progress.test/{status}", "retryable": True},
            ),
            seen_at_utc=NOW,
        )
        assert state.state_classification == STATE_PENDING_RUNNING_WITH_PROGRESS_URL
        assert state.should_resume_next is True
        assert state.retryable is True
        assert should_resume_queue_row(_queue(), state, resume_existing=True) is True


def test_policy_blocked_statuses_are_retryable_without_resume():
    for status in [
        "failed_without_retry_permission",
        "blocked_by_retry_policy",
        "not_attempted_policy_blocked",
        "skipped_retry_failed_without_permission",
    ]:
        state = state_record_from_result(
            _result(
                simulation_status=status,
                alpha_id="",
                simulation_url="",
                error_type=status,
                error_message=status,
                raw_result_summary={"retryable": True},
            ),
            seen_at_utc=NOW,
        )
        assert state.state_classification == STATE_FAILED_WITHOUT_PROGRESS_URL
        assert state.reason == status
        assert state.should_resume_next is False
        assert state.retryable is True


def test_skipped_limit_is_not_simulated_not_failed():
    state = state_record_from_result(
        _result(
            simulation_status="skipped_limit",
            alpha_id="",
            simulation_url="",
            error_message="max_submit_limit_reached",
            raw_result_summary={"limit_reason": "max_submit_limit_reached"},
        ),
        seen_at_utc=NOW,
    )

    assert state.state_classification == STATE_NOT_SIMULATED
    assert state.reason == "not_simulated"
    assert state.should_resume_next is False
    assert state.retryable is False


def test_skipped_limit_older_row_does_not_override_submitted_pending_monitor():
    skipped = state_record_from_result(
        _result(
            simulation_status="skipped_limit",
            alpha_id="",
            simulation_url="",
            error_message="max_submit_limit_reached",
        ),
        seen_at_utc="2026-05-21T00:00:01+00:00",
    )
    pending = state_record_from_result(
        _result(
            simulation_status="submitted_pending_monitor",
            alpha_id="",
            simulation_url="https://progress.test/pending",
            error_message="submit_only_checkpointed_progress_url",
        ),
        seen_at_utc="2026-05-21T00:00:02+00:00",
    )

    index = build_simulation_state_index([skipped, pending])
    record = index["queue_id:template_lab_queue_000001"]
    assert record.state_classification == STATE_PENDING_RUNNING_WITH_PROGRESS_URL
    assert record.should_resume_next is True


def test_bridge_artifacts_are_not_loaded_as_runtime_state(tmp_path):
    bridge_artifact = tmp_path / "template_lab_quality_gate_input_chunk_balanced_0001_p5h.jsonl"
    real_result = tmp_path / "template_lab_poll_only_results_chunk_balanced_0001_p5h.jsonl"
    payload = json.dumps(
        {
            "queue_id": "template_lab_queue_000001",
            "candidate_id": "candidate_001",
            "template_id": "template_001",
            "expression": "rank(close)",
            "simulation_status": "failed_without_retry_permission",
            "error_message": "failed_without_progress_url",
        }
    )
    bridge_artifact.write_text(payload + "\n", encoding="utf-8")
    real_result.write_text(payload + "\n", encoding="utf-8")

    rows = load_existing_simulation_results(str(tmp_path / "template_lab_*.jsonl"))

    assert len(rows) == 1
    assert rows[0]["_source_file"].endswith("template_lab_poll_only_results_chunk_balanced_0001_p5h.jsonl")


def test_derived_non_submitted_retry_policy_is_not_simulated():
    state = state_record_from_result(
        _result(
            simulation_status="failed_without_retry_permission",
            alpha_id="",
            simulation_url="",
            error_type="blocked_by_retry_policy",
            error_message="failed_without_progress_url",
            raw_result_summary={
                "state_classification": "failed_without_progress_url",
                "source_file": "template_lab_normalized_results_chunk_balanced_0001_p5h.jsonl;template_lab_poll_only_results_chunk_balanced_0001_p5h.jsonl",
            },
        ),
        seen_at_utc=NOW,
    )

    assert state.state_classification == STATE_NOT_SIMULATED
    assert state.reason == "not_simulated"


def test_poll_later_failed_with_progress_url_is_blocked_until_explicit_retry():
    state = state_record_from_result(
        _result(
            simulation_status="poll_later_failed",
            alpha_id="",
            simulation_url="https://progress.test/poll-later-failed",
            error_type="poll_later_failed",
            error_message="poll_later_failed",
        ),
        seen_at_utc=NOW,
    )

    assert state.state_classification == STATE_FAILED_WITHOUT_PROGRESS_URL
    assert state.reason == "poll_later_failed"
    assert state.should_resume_next is False
    assert state.retryable is True
    index = build_simulation_state_index([state])
    assert should_resume_queue_row(_queue(), index, resume_existing=True) is False
    assert should_resume_queue_row(_queue(), index, resume_existing=True, retry_poll_failed=True) is True


def test_retryable_submit_lifecycle_without_progress_does_not_resume():
    for status, error_type in [
        ("interrupted_before_progress_url", "user_interrupt_before_submit_confirmed"),
        ("submit_timeout_without_progress_url", "api_submit_timeout"),
        ("submit_timeout_without_progress_url", "api_submit_hard_timeout"),
        ("api_submit_hard_timeout", "api_submit_hard_timeout"),
        ("submit_failed_without_progress_url", "submit_failed_without_progress_url"),
    ]:
        state = state_record_from_result(
            _result(
                simulation_status=status,
                alpha_id="",
                simulation_url="",
                error_type=error_type,
                error_message=error_type,
                raw_result_summary={"retryable": True},
            ),
            seen_at_utc=NOW,
        )
        assert state.state_classification == STATE_FAILED_WITHOUT_PROGRESS_URL
        assert state.should_resume_next is False
        assert state.retryable is True
        if error_type == "api_submit_hard_timeout":
            assert state.reason == "api_submit_hard_timeout"


def test_fastexpr_failure_skipped_unless_retry_failed():
    row = _result(
        simulation_status="simulation_failed",
        alpha_id="",
        simulation_url="",
        error_message="FASTEXPR invalid expression: unknown variable",
        raw_result_summary={"success": False},
    )
    state = state_record_from_result(row, seen_at_utc=NOW)
    index = build_simulation_state_index([state])

    assert state.state_classification == STATE_FAILED_WITHOUT_PROGRESS_URL
    assert should_skip_queue_row(_queue(), index, retry_failed=False) is True
    assert should_skip_queue_row(_queue(), index, retry_failed=True) is False


def test_platform_api_failure_can_retry():
    row = _result(
        simulation_status="simulation_failed",
        alpha_id="",
        simulation_url="",
        error_message="HTTP 503 service unavailable from platform API",
        raw_result_summary={"success": False},
    )
    state = state_record_from_result(row, seen_at_utc=NOW)
    index = build_simulation_state_index([state])

    assert state.state_classification == STATE_FAILED_WITHOUT_PROGRESS_URL
    assert should_skip_queue_row(_queue(), index, retry_failed=False) is False


def test_duplicate_queue_id_dedup_keeps_completed_success():
    timeout = state_record_from_result(
        _result(
            simulation_status="simulation_failed",
            alpha_id="",
            simulation_url="https://progress.test/timeout",
            error_message="timeout",
            raw_result_summary={"progress_url": "https://progress.test/timeout", "stale_progress_warning": True},
        ),
        seen_at_utc="2026-05-21T00:00:01+00:00",
    )
    success = state_record_from_result(_result(alpha_id="alpha_winner"), seen_at_utc="2026-05-21T00:00:02+00:00")

    index = build_simulation_state_index([timeout, success])
    record = index["queue_id:template_lab_queue_000001"]

    assert record.state_classification == STATE_COMPLETED_SUCCESS
    assert record.alpha_id == "alpha_winner"
    assert should_skip_queue_row(_queue(), index) is True


def test_state_file_merge_deterministic(tmp_path):
    first = SimulationStateRecord(
        queue_id="q1",
        expression="rank(close)",
        state_classification=STATE_RUNTIME_TIMEOUT_WITH_PROGRESS_URL,
        simulation_url="https://progress.test/1",
        first_seen_at_utc="2026-05-21T00:00:01+00:00",
        last_seen_at_utc="2026-05-21T00:00:01+00:00",
        submit_count=1,
        reason="timeout",
    )
    second = SimulationStateRecord(
        queue_id="q1",
        expression="rank(close)",
        state_classification=STATE_COMPLETED_SUCCESS,
        alpha_id="alpha_1",
        simulation_url="https://progress.test/1",
        first_seen_at_utc="2026-05-21T00:00:02+00:00",
        last_seen_at_utc="2026-05-21T00:00:02+00:00",
        poll_count=1,
        reason="success",
    )

    merged_a = merge_state_records([first, second])
    merged_b = merge_state_records([second, first])

    assert merged_a.to_dict() == merged_b.to_dict()
    assert merged_a.state_classification == STATE_COMPLETED_SUCCESS
    assert merged_a.submit_count == 1
    assert merged_a.poll_count == 1

    out = tmp_path / "state.jsonl"
    write_simulation_state(out, [second, first])
    first_text = out.read_text(encoding="utf-8")
    write_simulation_state(out, [first, second])
    assert out.read_text(encoding="utf-8") == first_text
    decoded = [json.loads(line) for line in first_text.splitlines() if line.strip()]
    assert decoded[0]["state_classification"] == STATE_COMPLETED_SUCCESS


def test_load_existing_simulation_results_skips_malformed(tmp_path):
    path = tmp_path / "template_lab_results.jsonl"
    _write_jsonl(path, [_result()])
    path.write_text(path.read_text(encoding="utf-8") + "{bad json\n", encoding="utf-8")

    rows = load_existing_simulation_results(str(tmp_path / "template_lab_*.jsonl"), loaded_at_utc=NOW)

    assert len(rows) == 1
    assert rows[0]["_source_file"] == str(path)


def test_unique_state_records_deduplicates_by_queue_id():
    records = [
        state_record_from_result(_result(alpha_id="alpha_a"), seen_at_utc=NOW),
        state_record_from_result(_result(alpha_id="alpha_b"), seen_at_utc="2026-05-21T00:00:01+00:00"),
    ]

    unique = unique_state_records(records)

    assert len(unique) == 1
    assert unique[0].alpha_id == "alpha_b"


def test_metric_bearing_success_beats_later_existing_success_skip_state():
    success = state_record_from_result(
        _result(
            queue_id="template_lab_queue_000357",
            alpha_id="d5dL53XJ",
            sharpe=0.42,
            fitness=0.1,
            returns=0.0867,
            turnover=1.6506,
            drawdown=0.6818,
        ),
        seen_at_utc="2026-05-21T00:00:01+00:00",
    )
    skipped = state_record_from_result(
        _result(
            queue_id="template_lab_queue_000357",
            alpha_id="d5dL53XJ",
            simulation_status="skipped_existing_success",
            sharpe=None,
            fitness=None,
            returns=None,
            turnover=None,
            drawdown=None,
            error_message="existing_completed_success_with_alpha_id",
        ),
        seen_at_utc="2026-05-21T00:00:02+00:00",
    )

    merged = merge_state_records(success, skipped)
    index = build_simulation_state_index([success, skipped])

    assert merged.state_classification == STATE_COMPLETED_SUCCESS
    assert index["queue_id:template_lab_queue_000357"].state_classification == STATE_COMPLETED_SUCCESS
    assert should_skip_queue_row(_queue(queue_id="template_lab_queue_000357"), index) is True


def test_pending_progress_url_is_queue_scoped_not_expression_duplicate_success():
    expression = "rank(ts_delta(anl10_cpsnormal_increase_fy1,5))"
    success = state_record_from_result(
        _result(
            queue_id="template_lab_queue_000357",
            candidate_id="tlab_candidate_357",
            expression=expression,
            alpha_id="d5dL53XJ",
            simulation_status="simulation_succeeded",
            sharpe=0.42,
            fitness=0.1,
            returns=0.0867,
            turnover=1.6506,
            drawdown=0.6818,
        ),
        seen_at_utc=NOW,
    )
    pending = state_record_from_result(
        _result(
            queue_id="template_lab_queue_000302",
            candidate_id="tlab_candidate_302",
            expression=expression,
            alpha_id="",
            simulation_status="poll_once_pending",
            simulation_url="https://api.worldquantbrain.com/simulations/1DdihJeu15fK8NhouNiZEVf",
            sharpe=None,
            fitness=None,
            returns=None,
            turnover=None,
            drawdown=None,
            raw_result_summary={"state_classification": STATE_PENDING_RUNNING_WITH_PROGRESS_URL},
        ),
        seen_at_utc=NOW,
    )

    index = build_simulation_state_index([success, pending])
    pending_queue = _queue(
        queue_id="template_lab_queue_000302",
        candidate_id="tlab_candidate_302",
        expression=expression,
    )
    success_queue = _queue(
        queue_id="template_lab_queue_000357",
        candidate_id="tlab_candidate_357",
        expression=expression,
    )

    assert classify_existing_state(pending_queue, index) == STATE_PENDING_RUNNING_WITH_PROGRESS_URL
    assert should_resume_queue_row(pending_queue, index) is True
    assert should_skip_queue_row(pending_queue, index, skip_existing_success=True) is False
    assert classify_existing_state(success_queue, index) == STATE_COMPLETED_SUCCESS
    assert should_skip_queue_row(success_queue, index, skip_existing_success=True) is True


def test_pending_progress_url_beats_later_same_queue_contaminated_existing_success_skip():
    expression = "rank(ts_delta(anl10_cpsnormal_increase_fy1,5))"
    pending = state_record_from_result(
        _result(
            queue_id="template_lab_queue_000302",
            candidate_id="tlab_candidate_302",
            expression=expression,
            alpha_id="",
            simulation_status="submitted_pending_monitor",
            simulation_url="https://api.worldquantbrain.com/simulations/1DdihJeu15fK8NhouNiZEVf",
            sharpe=None,
            fitness=None,
            returns=None,
            turnover=None,
            drawdown=None,
            raw_result_summary={"state_classification": STATE_PENDING_RUNNING_WITH_PROGRESS_URL},
        ),
        seen_at_utc="2026-05-21T00:00:01+00:00",
    )
    contaminated_skip = state_record_from_result(
        _result(
            queue_id="template_lab_queue_000302",
            candidate_id="tlab_candidate_302",
            expression=expression,
            alpha_id="d5dL53XJ",
            simulation_status="skipped_existing_success_with_metrics",
            simulation_url="https://api.worldquantbrain.com/simulations/1L78KD5bz4LN9ak1h7SNsTaa",
            sharpe=0.42,
            fitness=0.1,
            returns=0.0867,
            turnover=1.6506,
            drawdown=0.6818,
            error_message="existing_completed_success_with_alpha_id",
            raw_result_summary={"state_classification": STATE_COMPLETED_SUCCESS},
        ),
        seen_at_utc="2026-05-21T00:00:02+00:00",
    )

    merged = merge_state_records(pending, contaminated_skip)
    index = build_simulation_state_index([pending, contaminated_skip])
    queue = _queue(
        queue_id="template_lab_queue_000302",
        candidate_id="tlab_candidate_302",
        expression=expression,
    )

    assert merged.state_classification == STATE_PENDING_RUNNING_WITH_PROGRESS_URL
    assert merged.alpha_id == ""
    assert merged.simulation_url == "https://api.worldquantbrain.com/simulations/1DdihJeu15fK8NhouNiZEVf"
    assert classify_existing_state(queue, index) == STATE_PENDING_RUNNING_WITH_PROGRESS_URL
    assert should_resume_queue_row(queue, index) is True
    assert should_skip_queue_row(queue, index, skip_existing_success=True) is False
