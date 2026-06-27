import inspect
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "generation_two" / "core"
TOOLS_DIR = ROOT / "generation_two" / "tools"
for module_path in (str(CORE_DIR), str(TOOLS_DIR)):
    if module_path not in sys.path:
        sys.path.insert(0, module_path)

import build_template_lab_result_bridge as bridge_cli
import template_lab_result_bridge as bridge
from template_lab_result_bridge import (
    BRIDGE_BLOCKED_BY_RETRY_POLICY,
    BRIDGE_COMPLETED_MISSING_METRICS,
    BRIDGE_EXISTING_SUCCESS_SKIPPED,
    BRIDGE_EXISTING_SUCCESS_SKIPPED_WITH_METRICS,
    BRIDGE_POLL_LATER_FAILED,
    BRIDGE_SKIPPED_LIMIT,
    build_existing_success_index,
    build_template_lab_feedback_bridge,
    classify_template_lab_result,
    deduplicate_bridge_records,
    enrich_result_with_queue_metadata,
    load_template_lab_queue_index,
    normalize_template_lab_result,
)


def _queue_row(**overrides):
    row = {
        "queue_id": "template_lab_queue_000001",
        "candidate_id": "tlab_candidate_001",
        "template_id": "tpl_seed_risk_model_002",
        "template_signature": "family_f0bfd347bbecf2e7a6f6",
        "expression": "rank(ts_min(ts_zscore(mdl140_qes_sinc_comp,10),60))",
        "economic_theme": "risk_adjusted_momentum",
        "economic_rationale": "Conservative lower-envelope model score normalization.",
        "generation_mode": "exploit",
        "field_family": "model_qes_score",
        "operator_family": ["rank", "ts_min", "ts_zscore"],
        "region": "USA",
        "universe": "TOP3000",
        "delay": 1,
        "neutralization": "SECTOR",
        "decay": 8,
        "truncation": 0.05,
        "pasteurization": "On",
        "unit_handling": "Verify",
        "nan_handling": "Off",
        "language": "Fast Expression",
        "source_template_score": 50,
        "source_template_status": "insufficient_evidence",
        "source_confidence_score": 0,
        "priority_score": 56.9,
    }
    row.update(overrides)
    return row


def _result_row(**overrides):
    row = {
        "queue_id": "template_lab_queue_000001",
        "candidate_id": None,
        "template_id": None,
        "expression": "rank(ts_min(ts_zscore(mdl140_qes_sinc_comp,10),60))",
        "simulation_status": "simulation_succeeded",
        "alpha_id": "Xgk39XY1",
        "sharpe": 0.3,
        "fitness": 0.11,
        "returns": 0.0166,
        "turnover": 0.0427,
        "drawdown": 0.0985,
        "margin": 0.000775,
        "long_count": 1159,
        "short_count": 1144,
        "simulation_url": "https://example.invalid/simulations/local-fixture",
        "error_message": "",
        "raw_result_summary": {"success": True},
    }
    row.update(overrides)
    return row


def _skipped_existing_row(**overrides):
    row = _result_row(
        simulation_status="skipped_existing_success",
        alpha_id="Xgk39XY1",
        sharpe=None,
        fitness=None,
        returns=None,
        turnover=None,
        drawdown=None,
        margin=None,
        long_count=None,
        short_count=None,
        error_message="existing_completed_success_with_alpha_id",
        raw_result_summary={"state_classification": "completed_success", "source_file": ""},
    )
    row.update(overrides)
    return row


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_enriches_candidate_id_and_template_id_by_queue_id():
    enriched = enrich_result_with_queue_metadata(_result_row(), {"template_lab_queue_000001": _queue_row()})
    assert enriched["candidate_id"] == "tlab_candidate_001"
    assert enriched["template_id"] == "tpl_seed_risk_model_002"
    assert enriched["economic_theme"] == "risk_adjusted_momentum"
    assert "candidate_id" in enriched["bridge_enriched_fields"]
    assert "template_id" in enriched["bridge_enriched_fields"]


def test_result_values_override_queue_values_only_when_non_empty():
    result = _result_row(candidate_id="result_candidate", template_id="")
    enriched = enrich_result_with_queue_metadata(result, {"template_lab_queue_000001": _queue_row(template_id="queue_template")})
    assert enriched["candidate_id"] == "result_candidate"
    assert enriched["template_id"] == "queue_template"


def test_skipped_max_batch_size_becomes_not_simulated():
    row = _result_row(alpha_id="", simulation_status="skipped_max_batch_size", error_message="not_selected_due_to_max_batch_size")
    assert classify_template_lab_result(row) == "not_simulated"
    normalized = normalize_template_lab_result(enrich_result_with_queue_metadata(row, {"template_lab_queue_000001": _queue_row()}))
    assert normalized["bridge_status"] == "not_simulated"
    assert normalized["normalized_status"] == "unknown"
    assert normalized["error_type"] == "not_simulated"


def test_skipped_limit_is_neutral_insufficient_data_not_failed(tmp_path):
    queue = tmp_path / "queue.jsonl"
    results = tmp_path / "results.jsonl"
    _write_jsonl(queue, [_queue_row()])
    _write_jsonl(
        results,
        [
            _result_row(
                alpha_id="",
                simulation_status="skipped_limit",
                error_message="max_submit_limit_reached",
                simulation_url="",
                sharpe=None,
                fitness=None,
            )
        ],
    )

    normalized = normalize_template_lab_result(
        enrich_result_with_queue_metadata(_read_jsonl(results)[0], {"template_lab_queue_000001": _queue_row()})
    )
    assert normalized["bridge_status"] == BRIDGE_SKIPPED_LIMIT
    assert normalized["normalized_status"] == "skipped_limit"
    assert normalized["error_type"] == "max_submit_limit_reached"

    result = bridge_cli.build_template_lab_result_bridge_outputs(
        results_glob=str(results),
        queue=queue,
        chunks_glob=str(tmp_path / "missing_chunks_*.jsonl"),
        out_normalized=tmp_path / "normalized.jsonl",
        out_quality_input=tmp_path / "quality_input.jsonl",
        out_quality_results=tmp_path / "quality.jsonl",
        out_submit_review=tmp_path / "submit.jsonl",
        out_rejected=tmp_path / "rejected.jsonl",
        out_timeout=tmp_path / "timeout.jsonl",
        summary_out=tmp_path / "summary.md",
        out_template_feedback=tmp_path / "feedback.jsonl",
        out_template_scorecard=tmp_path / "scorecard.jsonl",
        out_template_active=tmp_path / "active.jsonl",
        out_template_cooldown=tmp_path / "cooldown.jsonl",
        out_template_retired=tmp_path / "retired.jsonl",
        template_feedback_summary_out=tmp_path / "feedback.md",
        run_quality_gate=True,
        run_template_feedback=True,
        dry_run=True,
    )
    assert result["bridge"]["summary"]["bridge_status_distribution"] == {BRIDGE_SKIPPED_LIMIT: 1}
    assert result["bridge"]["summary"]["failed_count"] == 0
    decision = result["quality_gate"]["decisions"][0]
    assert decision["gate_decision"] == "insufficient_data"
    assert decision["gate_reason"] == "max_submit_limit_reached"
    assert decision["is_template_failure"] is False
    feedback = result["template_feedback"]["feedback_records"][0]
    assert feedback["feedback_signal"] == "insufficient_data_neutral"
    assert feedback["punish_template"] is False


def test_poll_only_no_progress_url_maps_to_skipped_limit_not_failed(tmp_path):
    queue = tmp_path / "queue.jsonl"
    results = tmp_path / "results.jsonl"
    queue_rows = [
        _queue_row(queue_id=f"template_lab_queue_00000{index}", candidate_id=f"cand_{index}", template_id=f"tpl_{index}")
        for index in range(1, 5)
    ]
    result_rows = [
        _result_row(
            queue_id=f"template_lab_queue_00000{index}",
            candidate_id=f"cand_{index}",
            template_id=f"tpl_{index}",
            alpha_id="",
            simulation_status="poll_only_no_progress_url",
            error_message="poll_only_requires_existing_progress_url",
            simulation_url="",
            sharpe=None,
            fitness=None,
        )
        for index in range(1, 5)
    ]
    _write_jsonl(queue, queue_rows)
    _write_jsonl(results, result_rows)

    result = bridge_cli.build_template_lab_result_bridge_outputs(
        results_glob=str(results),
        queue=queue,
        chunks_glob=str(tmp_path / "missing_chunks_*.jsonl"),
        out_normalized=tmp_path / "normalized.jsonl",
        out_quality_input=tmp_path / "quality_input.jsonl",
        out_quality_results=tmp_path / "quality.jsonl",
        out_submit_review=tmp_path / "submit.jsonl",
        out_rejected=tmp_path / "rejected.jsonl",
        out_timeout=tmp_path / "timeout.jsonl",
        summary_out=tmp_path / "summary.md",
        out_template_feedback=tmp_path / "feedback.jsonl",
        out_template_scorecard=tmp_path / "scorecard.jsonl",
        out_template_active=tmp_path / "active.jsonl",
        out_template_cooldown=tmp_path / "cooldown.jsonl",
        out_template_retired=tmp_path / "retired.jsonl",
        template_feedback_summary_out=tmp_path / "feedback.md",
        run_quality_gate=True,
        run_template_feedback=True,
        dry_run=True,
    )

    summary = result["bridge"]["summary"]
    assert summary["bridge_status_distribution"] == {BRIDGE_SKIPPED_LIMIT: 4}
    assert summary["failed_count"] == 0
    assert summary["rows_with_template_id"] == 4
    assert summary["rows_newly_enriched_template_id"] == 0
    assert result["quality_gate"]["summary"]["reason_distribution"] == {"not_submitted_due_to_limit": 4}
    assert result["template_feedback"]["summary"]["feedback_signal_distribution"] == {"insufficient_data_neutral": 4}


def test_simulation_succeeded_with_alpha_id_becomes_simulated_success():
    row = normalize_template_lab_result(enrich_result_with_queue_metadata(_result_row(), {"template_lab_queue_000001": _queue_row()}))
    assert row["bridge_status"] == "simulated_success"
    assert row["normalized_status"] == "success"
    assert row["alpha_id"] == "Xgk39XY1"


def test_simulation_succeeded_with_alpha_id_missing_metrics_is_not_success():
    raw = _result_row(sharpe=None, fitness=None, returns=None, turnover=None, drawdown=None, margin=None)
    row = normalize_template_lab_result(enrich_result_with_queue_metadata(raw, {"template_lab_queue_000001": _queue_row()}))
    assert row["bridge_status"] == BRIDGE_COMPLETED_MISSING_METRICS
    assert row["normalized_status"] == BRIDGE_COMPLETED_MISSING_METRICS
    assert row["error_type"] == "alpha_details_missing"
    assert row["alpha_id"] == "Xgk39XY1"
    assert row["template_id"] == "tpl_seed_risk_model_002"


def test_completed_missing_metrics_quality_and_feedback_are_lifecycle_neutral(tmp_path):
    results = tmp_path / "results.jsonl"
    results.write_text(
        json.dumps(
            _result_row(
                simulation_status="simulation_completed_missing_metrics",
                sharpe=None,
                fitness=None,
                returns=None,
                turnover=None,
                drawdown=None,
                margin=None,
                error_type="alpha_details_missing",
                error_message="alpha_details_missing",
            )
        )
        + "\n",
        encoding="utf-8",
    )
    queue = tmp_path / "queue.jsonl"
    queue.write_text(json.dumps(_queue_row()) + "\n", encoding="utf-8")

    result = bridge_cli.build_template_lab_result_bridge_outputs(
        results_glob=str(results),
        queue=queue,
        chunks_glob=str(queue),
        out_normalized=tmp_path / "normalized.jsonl",
        out_quality_input=tmp_path / "quality_input.jsonl",
        out_quality_results=tmp_path / "quality.jsonl",
        out_submit_review=tmp_path / "submit_review.jsonl",
        out_rejected=tmp_path / "rejected.jsonl",
        out_timeout=tmp_path / "timeout.jsonl",
        summary_out=tmp_path / "bridge.md",
        quality_summary_out=tmp_path / "quality.md",
        out_template_feedback=tmp_path / "feedback.jsonl",
        out_template_scorecard=tmp_path / "scorecard.jsonl",
        out_template_active=tmp_path / "active.jsonl",
        out_template_cooldown=tmp_path / "cooldown.jsonl",
        out_template_retired=tmp_path / "retired.jsonl",
        template_feedback_summary_out=tmp_path / "feedback.md",
        run_quality_gate=True,
        run_template_feedback=True,
        dry_run=True,
    )

    assert result["bridge"]["summary"]["bridge_status_distribution"] == {BRIDGE_COMPLETED_MISSING_METRICS: 1}
    assert result["bridge"]["summary"]["completed_missing_metrics"] == 1
    assert result["bridge"]["summary"]["rows_with_alpha_id_but_missing_metrics"] == 1
    assert result["quality_gate"]["summary"]["decision_distribution"] == {"retry_or_ignore": 1}
    assert result["quality_gate"]["summary"]["reason_distribution"] == {BRIDGE_COMPLETED_MISSING_METRICS: 1}
    assert result["template_feedback"]["summary"]["feedback_signal_distribution"] == {"lifecycle_neutral": 1}


def test_skipped_existing_success_is_lifecycle_status_not_failed():
    row = normalize_template_lab_result(enrich_result_with_queue_metadata(_skipped_existing_row(), {"template_lab_queue_000001": _queue_row()}))
    assert classify_template_lab_result(_skipped_existing_row()) == BRIDGE_EXISTING_SUCCESS_SKIPPED
    assert row["bridge_status"] == BRIDGE_EXISTING_SUCCESS_SKIPPED
    assert row["normalized_status"] == BRIDGE_EXISTING_SUCCESS_SKIPPED
    assert row["error_type"] == BRIDGE_EXISTING_SUCCESS_SKIPPED
    assert row["already_counted"] is True
    assert row["existing_success_alpha_id"] == "Xgk39XY1"
    assert row["error_type"] != "platform_error"


def test_weak_metrics_are_preserved_and_not_discarded():
    row = normalize_template_lab_result(enrich_result_with_queue_metadata(_result_row(), {"template_lab_queue_000001": _queue_row()}))
    assert row["sharpe"] == 0.3
    assert row["fitness"] == 0.11
    assert row["turnover"] == 0.0427


def test_missing_queue_metadata_is_reported_but_does_not_crash():
    result = build_template_lab_feedback_bridge(results=[_result_row(queue_id="missing")], queue_index={})
    normalized = result["normalized"][0]
    assert normalized["queue_metadata_found"] is False
    assert normalized["template_id"] is None
    assert result["summary"]["rows_still_missing_template_id"] == 1


def test_dedup_by_alpha_id_keeps_most_informative_record():
    success = normalize_template_lab_result(_result_row(alpha_id="same_alpha", simulation_status="simulation_succeeded"))
    timeout = normalize_template_lab_result(_result_row(alpha_id="same_alpha", simulation_status="simulation_stale_timeout", error_message="timeout"))
    deduped = deduplicate_bridge_records([timeout, success])
    assert len(deduped) == 1
    assert deduped[0]["bridge_status"] == "simulated_success"


def test_dedup_by_queue_expression_settings_when_alpha_id_missing():
    first = normalize_template_lab_result(_result_row(alpha_id="", simulation_status="skipped_max_batch_size", error_message="not_selected_due_to_max_batch_size"))
    second = normalize_template_lab_result(_result_row(alpha_id="", simulation_status="skipped_max_batch_size", error_message="not_selected_due_to_max_batch_size"))
    deduped = deduplicate_bridge_records([first, second])
    assert len(deduped) == 1
    assert deduped[0]["dedup_method"] == "queue_expression_settings"


def test_quality_gate_input_schema_contains_required_fields():
    row = build_template_lab_feedback_bridge(results=[_result_row()], queue_index={"template_lab_queue_000001": _queue_row()})["quality_gate_input"][0]
    for key in [
        "result_id",
        "queue_id",
        "candidate_id",
        "template_id",
        "expression",
        "normalized_status",
        "candidate_hash",
        "family_hash",
        "simulation_status",
        "bridge_status",
        "raw_payload",
    ]:
        assert key in row


def test_skipped_existing_success_excluded_from_quality_gate_by_default():
    result = build_template_lab_feedback_bridge(
        results=[_skipped_existing_row()],
        queue_index={"template_lab_queue_000001": _queue_row()},
    )
    assert result["normalized"][0]["bridge_status"] == BRIDGE_EXISTING_SUCCESS_SKIPPED
    assert result["quality_gate_input"] == []
    assert result["summary"]["existing_success_skipped_count"] == 1
    assert result["summary"]["quality_gate_excluded_existing_success_count"] == 1
    assert result["summary"]["failed_count"] == 0


def test_skipped_existing_success_recovers_metrics_from_prior_success_source_file(tmp_path):
    prior = tmp_path / "prior_success.jsonl"
    _write_jsonl(prior, [_result_row(sharpe=1.42, fitness=1.05, turnover=0.123, source_file="ignored")])
    skipped = _skipped_existing_row(raw_result_summary={"state_classification": "completed_success", "source_file": str(prior)})

    result = build_template_lab_feedback_bridge(
        results=[skipped],
        queue_index={"template_lab_queue_000001": _queue_row()},
    )

    normalized = result["normalized"][0]
    assert normalized["bridge_status"] == BRIDGE_EXISTING_SUCCESS_SKIPPED_WITH_METRICS
    assert normalized["sharpe"] == 1.42
    assert normalized["fitness"] == 1.05
    assert normalized["turnover"] == 0.123
    assert normalized["existing_success_source_file"] == str(prior)
    assert normalized["existing_success_source_status"] == "simulation_succeeded"
    assert result["quality_gate_input"] == []
    assert result["summary"]["rows_with_alpha_id_but_missing_metrics"] == 0
    assert result["summary"]["existing_success_skipped_with_metrics_count"] == 1
    assert result["summary"]["existing_success_skipped_missing_metrics_count"] == 0
    assert result["summary"]["metric_preserved_from_existing_success_count"] == 1


def test_chunk_bridge_recovers_existing_success_metrics_from_historical_same_queue_alpha(tmp_path):
    queue = tmp_path / "queue.jsonl"
    current = tmp_path / "current.jsonl"
    historical = tmp_path / "historical.jsonl"
    _write_jsonl(queue, [_queue_row(queue_id="template_lab_queue_000357")])
    _write_jsonl(
        current,
        [
            _skipped_existing_row(
                queue_id="template_lab_queue_000357",
                alpha_id="d5dL53XJ",
                sharpe=None,
                fitness=None,
                returns=None,
                turnover=None,
                drawdown=None,
                margin=None,
            )
        ],
    )
    _write_jsonl(
        historical,
        [
            _result_row(
                queue_id="template_lab_queue_000357",
                alpha_id="d5dL53XJ",
                sharpe=0.42,
                fitness=0.1,
                returns=0.0867,
                turnover=1.6506,
                drawdown=0.6818,
                margin=0.000105,
                long_count=11,
                short_count=12,
            )
        ],
    )

    result = bridge_cli.build_template_lab_result_bridge_outputs(
        results_glob=str(current),
        historical_results_glob=str(historical),
        queue=queue,
        chunks_glob=str(tmp_path / "missing_chunks_*.jsonl"),
        out_normalized=tmp_path / "normalized.jsonl",
        out_quality_input=tmp_path / "quality_input.jsonl",
        out_quality_results=tmp_path / "quality.jsonl",
        out_submit_review=tmp_path / "submit.jsonl",
        out_rejected=tmp_path / "rejected.jsonl",
        out_timeout=tmp_path / "timeout.jsonl",
        summary_out=tmp_path / "summary.md",
        run_quality_gate=True,
        dry_run=True,
    )

    normalized = result["bridge"]["normalized"][0]
    assert normalized["bridge_status"] == BRIDGE_EXISTING_SUCCESS_SKIPPED_WITH_METRICS
    assert normalized["sharpe"] == 0.42
    assert normalized["fitness"] == 0.1
    assert normalized["returns"] == 0.0867
    assert normalized["turnover"] == 1.6506
    assert normalized["drawdown"] == 0.6818
    assert result["bridge"]["quality_gate_input"] == []
    assert result["quality_gate"]["decisions"] == []
    assert result["bridge"]["summary"]["rows_with_alpha_id_but_missing_metrics"] == 0
    assert result["bridge"]["summary"]["existing_success_skipped_with_metrics_count"] == 1
    assert result["bridge"]["summary"]["metric_preserved_from_existing_success_count"] == 1


def test_chunk_bridge_recovers_existing_success_metrics_from_metric_bearing_skip_history(tmp_path):
    queue = tmp_path / "queue.jsonl"
    current = tmp_path / "current.jsonl"
    historical = tmp_path / "historical.jsonl"
    _write_jsonl(queue, [_queue_row(queue_id="template_lab_queue_000357")])
    _write_jsonl(
        current,
        [
            _skipped_existing_row(
                queue_id="template_lab_queue_000357",
                alpha_id="d5dL53XJ",
                sharpe=None,
                fitness=None,
                returns=None,
                turnover=None,
                drawdown=None,
            )
        ],
    )
    _write_jsonl(
        historical,
        [
            _skipped_existing_row(
                queue_id="template_lab_queue_000357",
                alpha_id="d5dL53XJ",
                simulation_status="skipped_existing_success_with_metrics",
                sharpe=0.42,
                fitness=0.1,
                returns=0.0867,
                turnover=1.6506,
                drawdown=0.6818,
            )
        ],
    )

    result = bridge_cli.build_template_lab_result_bridge_outputs(
        results_glob=str(current),
        historical_results_glob=str(historical),
        queue=queue,
        chunks_glob=str(tmp_path / "missing_chunks_*.jsonl"),
        out_normalized=tmp_path / "normalized.jsonl",
        out_quality_input=tmp_path / "quality_input.jsonl",
        summary_out=tmp_path / "summary.md",
        dry_run=True,
    )

    normalized = result["bridge"]["normalized"][0]
    assert normalized["bridge_status"] == BRIDGE_EXISTING_SUCCESS_SKIPPED_WITH_METRICS
    assert normalized["sharpe"] == 0.42
    assert normalized["fitness"] == 0.1
    assert normalized["returns"] == 0.0867
    assert normalized["turnover"] == 1.6506
    assert normalized["drawdown"] == 0.6818
    assert result["bridge"]["quality_gate_input"] == []
    assert result["bridge"]["summary"]["rows_with_alpha_id_but_missing_metrics"] == 0
    assert result["bridge"]["summary"]["metric_preserved_from_existing_success_count"] == 1


def test_chunk_bridge_ignores_derived_artifacts_for_historical_metric_recovery(tmp_path):
    queue = tmp_path / "queue.jsonl"
    current = tmp_path / "current.jsonl"
    historical = tmp_path / "template_lab_normalized_results_chunk_0001.jsonl"
    _write_jsonl(queue, [_queue_row(queue_id="template_lab_queue_000357")])
    _write_jsonl(
        current,
        [
            _skipped_existing_row(
                queue_id="template_lab_queue_000357",
                alpha_id="d5dL53XJ",
                sharpe=None,
                fitness=None,
                returns=None,
                turnover=None,
                drawdown=None,
            )
        ],
    )
    _write_jsonl(
        historical,
        [
            _result_row(
                queue_id="template_lab_queue_000357",
                alpha_id="d5dL53XJ",
                sharpe=0.42,
                fitness=0.1,
                returns=0.0867,
                turnover=1.6506,
                drawdown=0.6818,
            )
        ],
    )

    result = bridge_cli.build_template_lab_result_bridge_outputs(
        results_glob=str(current),
        historical_results_glob=str(historical),
        queue=queue,
        chunks_glob=str(tmp_path / "missing_chunks_*.jsonl"),
        out_normalized=tmp_path / "normalized.jsonl",
        out_quality_input=tmp_path / "quality_input.jsonl",
        summary_out=tmp_path / "summary.md",
        dry_run=True,
    )

    normalized = result["bridge"]["normalized"][0]
    assert normalized["bridge_status"] == BRIDGE_EXISTING_SUCCESS_SKIPPED
    assert normalized["sharpe"] is None
    assert normalized["metric_preserved_from_existing_success"] is False
    assert result["bridge"]["summary"]["historical_result_rows_loaded"] == 0


def test_chunk_bridge_does_not_recover_existing_success_metrics_by_expression_only(tmp_path):
    expression = "rank(ts_delta(anl10_cpsnormal_increase_fy1,5))"
    queue = tmp_path / "queue.jsonl"
    current = tmp_path / "current.jsonl"
    historical = tmp_path / "historical.jsonl"
    _write_jsonl(queue, [_queue_row(queue_id="template_lab_queue_000302", candidate_id="cand_302", expression=expression)])
    _write_jsonl(
        current,
        [
            _skipped_existing_row(
                queue_id="template_lab_queue_000302",
                candidate_id="cand_302",
                alpha_id="",
                expression=expression,
            )
        ],
    )
    _write_jsonl(
        historical,
        [
            _result_row(
                queue_id="template_lab_queue_000357",
                candidate_id="cand_357",
                alpha_id="d5dL53XJ",
                expression=expression,
                sharpe=0.42,
                fitness=0.1,
            )
        ],
    )

    result = bridge_cli.build_template_lab_result_bridge_outputs(
        results_glob=str(current),
        historical_results_glob=str(historical),
        queue=queue,
        chunks_glob=str(tmp_path / "missing_chunks_*.jsonl"),
        out_normalized=tmp_path / "normalized.jsonl",
        out_quality_input=tmp_path / "quality_input.jsonl",
        summary_out=tmp_path / "summary.md",
        dry_run=True,
    )

    normalized = result["bridge"]["normalized"][0]
    assert normalized["bridge_status"] == BRIDGE_EXISTING_SUCCESS_SKIPPED
    assert normalized["alpha_id"] is None
    assert normalized["sharpe"] is None
    assert normalized["metric_preserved_from_existing_success"] is False


def test_metric_bearing_success_beats_later_existing_success_skip_in_bridge():
    success = normalize_template_lab_result(_result_row(alpha_id="d5dL53XJ", queue_id="template_lab_queue_000357"))
    skipped = normalize_template_lab_result(
        _skipped_existing_row(alpha_id="d5dL53XJ", queue_id="template_lab_queue_000357"),
        existing_success_index={"alpha_id:d5dL53XJ": _result_row(alpha_id="d5dL53XJ", queue_id="template_lab_queue_000357")},
    )

    deduped = deduplicate_bridge_records([skipped, success])

    assert len(deduped) == 1
    assert deduped[0]["bridge_status"] == "simulated_success"
    assert deduped[0]["sharpe"] == 0.3


def test_raw_metric_success_beats_preserved_skip_with_extra_metadata():
    success = normalize_template_lab_result(
        _result_row(
            alpha_id="d5dL53XJ",
            queue_id="template_lab_queue_000357",
            candidate_id=None,
            template_id=None,
            simulation_url="",
        )
    )
    skipped = normalize_template_lab_result(
        _skipped_existing_row(
            alpha_id="d5dL53XJ",
            queue_id="template_lab_queue_000357",
            candidate_id="tlab_candidate_357",
            template_id="tpl_extra",
            simulation_url="https://example.invalid/skip",
        ),
        existing_success_index={"alpha_id:d5dL53XJ": _result_row(alpha_id="d5dL53XJ", queue_id="template_lab_queue_000357")},
    )

    deduped = deduplicate_bridge_records([skipped, success])

    assert len(deduped) == 1
    assert deduped[0]["bridge_status"] == "simulated_success"
    assert deduped[0]["metric_preserved_from_existing_success"] is False


def test_existing_success_metric_recovery_does_not_cross_queue_by_expression():
    expression = "rank(ts_delta(anl10_cpsnormal_increase_fy1,5))"
    success_357 = _result_row(
        queue_id="template_lab_queue_000357",
        candidate_id="tlab_candidate_357",
        alpha_id="d5dL53XJ",
        expression=expression,
        sharpe=0.42,
        fitness=0.1,
        returns=0.0867,
        turnover=1.6506,
        drawdown=0.6818,
    )
    skipped_302 = _skipped_existing_row(
        queue_id="template_lab_queue_000302",
        candidate_id="tlab_candidate_302",
        alpha_id="",
        expression=expression,
    )

    normalized = normalize_template_lab_result(
        skipped_302,
        existing_success_index={"expr_settings:dummy": success_357, **build_existing_success_index([success_357])},
    )

    assert normalized["bridge_status"] == BRIDGE_EXISTING_SUCCESS_SKIPPED
    assert normalized["alpha_id"] is None
    assert normalized["sharpe"] is None
    assert normalized["metric_preserved_from_existing_success"] is False


def test_pending_progress_and_success_same_expression_keep_separate_bridge_records():
    expression = "rank(ts_delta(anl10_cpsnormal_increase_fy1,5))"
    pending_302 = _result_row(
        queue_id="template_lab_queue_000302",
        candidate_id="tlab_candidate_302",
        alpha_id="",
        expression=expression,
        simulation_status="poll_once_pending",
        simulation_url="https://api.worldquantbrain.com/simulations/1DdihJeu15fK8NhouNiZEVf",
        sharpe=None,
        fitness=None,
        returns=None,
        turnover=None,
        drawdown=None,
        raw_result_summary={"state_classification": "pending_or_running_with_progress_url"},
    )
    success_357 = _result_row(
        queue_id="template_lab_queue_000357",
        candidate_id="tlab_candidate_357",
        alpha_id="d5dL53XJ",
        expression=expression,
        sharpe=0.42,
        fitness=0.1,
        returns=0.0867,
        turnover=1.6506,
        drawdown=0.6818,
    )

    result = build_template_lab_feedback_bridge(results=[pending_302, success_357], queue_index={})
    by_queue = {row["queue_id"]: row for row in result["normalized"]}

    assert by_queue["template_lab_queue_000302"]["bridge_status"] == "poll_once_pending"
    assert by_queue["template_lab_queue_000302"]["alpha_id"] is None
    assert by_queue["template_lab_queue_000357"]["bridge_status"] == "simulated_success"
    assert by_queue["template_lab_queue_000357"]["alpha_id"] == "d5dL53XJ"


def test_latest_bridge_summary_displays_preserved_existing_success_metrics(tmp_path):
    prior = tmp_path / "prior_success.jsonl"
    queue = tmp_path / "queue.jsonl"
    results = tmp_path / "results.jsonl"
    _write_jsonl(queue, [_queue_row(queue_id="template_lab_queue_000357")])
    _write_jsonl(prior, [_result_row(queue_id="template_lab_queue_000357", alpha_id="d5dL53XJ", sharpe=0.42, fitness=0.1)])
    _write_jsonl(
        results,
        [
            _skipped_existing_row(
                queue_id="template_lab_queue_000357",
                alpha_id="d5dL53XJ",
                raw_result_summary={"state_classification": "completed_success", "source_file": str(prior)},
            )
        ],
    )

    result = bridge_cli.build_template_lab_result_bridge_outputs(
        results_glob=str(results),
        queue=queue,
        chunks_glob=str(tmp_path / "missing_chunks_*.jsonl"),
        out_normalized=tmp_path / "normalized.jsonl",
        out_quality_input=tmp_path / "quality_input.jsonl",
        summary_out=tmp_path / "summary.md",
        dry_run=True,
    )

    text = result["summary_text"]
    assert "existing_success_skipped_with_metrics count: 1" in text
    assert "rows with alpha_id but missing metrics: 0" in text
    assert "queue_id=template_lab_queue_000357" in text
    assert "sharpe=0.42 fitness=0.1" in text


def test_skipped_existing_success_without_recovered_metrics_still_not_failure():
    result = build_template_lab_feedback_bridge(
        results=[_skipped_existing_row()],
        queue_index={"template_lab_queue_000001": _queue_row()},
    )

    normalized = result["normalized"][0]
    assert normalized["sharpe"] is None
    assert normalized["fitness"] is None
    assert normalized["bridge_status"] == BRIDGE_EXISTING_SUCCESS_SKIPPED
    assert normalized["error_type"] != "platform_error"
    assert result["summary"]["failed_count"] == 0


def test_optional_quality_gate_run_classifies_not_simulated_safely(tmp_path):
    queue = tmp_path / "queue.jsonl"
    results = tmp_path / "results_0001.jsonl"
    _write_jsonl(queue, [_queue_row()])
    _write_jsonl(results, [_result_row(alpha_id="", simulation_status="skipped_max_batch_size", error_message="not_selected_due_to_max_batch_size")])
    result = bridge_cli.build_template_lab_result_bridge_outputs(
        results_glob=str(results),
        queue=queue,
        chunks_glob=str(tmp_path / "missing_chunks_*.jsonl"),
        out_normalized=tmp_path / "normalized.jsonl",
        out_quality_input=tmp_path / "quality_input.jsonl",
        out_quality_results=tmp_path / "quality.jsonl",
        out_submit_review=tmp_path / "submit.jsonl",
        out_rejected=tmp_path / "rejected.jsonl",
        out_timeout=tmp_path / "timeout.jsonl",
        summary_out=tmp_path / "summary.md",
        quality_summary_out=tmp_path / "quality.md",
        run_quality_gate=True,
        dry_run=True,
    )
    decision = result["quality_gate"]["decisions"][0]
    assert decision["gate_decision"] == "insufficient_data"
    assert decision["gate_reason"] == "not_simulated"
    assert decision["is_template_failure"] is False


def test_optional_quality_gate_excludes_skipped_existing_success(tmp_path):
    queue = tmp_path / "queue.jsonl"
    results = tmp_path / "results_0001.jsonl"
    _write_jsonl(queue, [_queue_row()])
    _write_jsonl(results, [_skipped_existing_row()])
    result = bridge_cli.build_template_lab_result_bridge_outputs(
        results_glob=str(results),
        queue=queue,
        chunks_glob=str(tmp_path / "missing_chunks_*.jsonl"),
        out_normalized=tmp_path / "normalized.jsonl",
        out_quality_input=tmp_path / "quality_input.jsonl",
        out_quality_results=tmp_path / "quality.jsonl",
        out_submit_review=tmp_path / "submit.jsonl",
        out_rejected=tmp_path / "rejected.jsonl",
        out_timeout=tmp_path / "timeout.jsonl",
        summary_out=tmp_path / "summary.md",
        quality_summary_out=tmp_path / "quality.md",
        out_template_feedback=tmp_path / "feedback.jsonl",
        out_template_scorecard=tmp_path / "scorecard.jsonl",
        out_template_active=tmp_path / "active.jsonl",
        out_template_cooldown=tmp_path / "cooldown.jsonl",
        out_template_retired=tmp_path / "retired.jsonl",
        template_feedback_summary_out=tmp_path / "feedback.md",
        run_quality_gate=True,
        run_template_feedback=True,
        dry_run=True,
    )
    assert result["quality_gate"]["decisions"] == []
    assert result["quality_gate"]["summary"]["total_input_records"] == 0
    assert result["bridge"]["summary"]["quality_gate_excluded_existing_success_count"] == 1
    assert result["template_feedback"]["feedback_records"] == []


def test_submit_lifecycle_statuses_are_retry_or_ignore_and_neutral(tmp_path):
    queue = tmp_path / "queue.jsonl"
    results = tmp_path / "results_0001.jsonl"
    rows = [
        _result_row(
            simulation_status="submitted_pending_monitor",
            alpha_id="",
            simulation_url="https://progress.test/pending",
            error_type="submitted_pending_monitor",
            error_message="submitted_progress_url_checkpoint",
        ),
        _result_row(
            queue_id="template_lab_queue_000002",
            simulation_status="interrupted_with_progress_url",
            alpha_id="",
            simulation_url="https://progress.test/interrupted",
            error_type="user_interrupt_after_submit",
            error_message="keyboard_interrupt_after_progress_url",
        ),
        _result_row(
            queue_id="template_lab_queue_000003",
            simulation_status="submit_timeout_without_progress_url",
            alpha_id="",
            simulation_url="",
            error_type="api_submit_timeout",
            error_message="api_submit_timeout",
        ),
        _result_row(
            queue_id="template_lab_queue_000006",
            simulation_status="submit_timeout_without_progress_url",
            alpha_id="",
            simulation_url="",
            error_type="api_submit_hard_timeout",
            error_message="submit_hard_timeout_after_7_seconds",
        ),
        _result_row(
            queue_id="template_lab_queue_000004",
            simulation_status="submit_failed_without_progress_url",
            alpha_id="",
            simulation_url="",
            error_type="submit_failed_without_progress_url",
            error_message="submit_simulation_returned_no_progress_url",
        ),
        _result_row(
            queue_id="template_lab_queue_000005",
            simulation_status="interrupted_before_progress_url",
            alpha_id="",
            simulation_url="",
            error_type="user_interrupt_before_submit_confirmed",
            error_message="keyboard_interrupt_before_progress_url",
        ),
    ]
    _write_jsonl(queue, [_queue_row()])
    _write_jsonl(results, rows)

    result = bridge_cli.build_template_lab_result_bridge_outputs(
        results_glob=str(results),
        queue=queue,
        chunks_glob=str(tmp_path / "missing_chunks_*.jsonl"),
        out_normalized=tmp_path / "normalized.jsonl",
        out_quality_input=tmp_path / "quality_input.jsonl",
        out_quality_results=tmp_path / "quality.jsonl",
        out_submit_review=tmp_path / "submit.jsonl",
        out_rejected=tmp_path / "rejected.jsonl",
        out_timeout=tmp_path / "timeout.jsonl",
        summary_out=tmp_path / "summary.md",
        out_template_feedback=tmp_path / "feedback.jsonl",
        out_template_scorecard=tmp_path / "scorecard.jsonl",
        out_template_active=tmp_path / "active.jsonl",
        out_template_cooldown=tmp_path / "cooldown.jsonl",
        out_template_retired=tmp_path / "retired.jsonl",
        template_feedback_summary_out=tmp_path / "feedback.md",
        run_quality_gate=True,
        run_template_feedback=True,
        dry_run=True,
    )

    decisions = result["quality_gate"]["decisions"]
    assert {row["gate_decision"] for row in decisions} == {"retry_or_ignore"}
    assert "platform_error" not in {row["gate_reason"] for row in decisions}
    assert all(row["is_template_failure"] is False for row in decisions)
    feedback = result["template_feedback"]["feedback_records"]
    assert {row["feedback_signal"] for row in feedback} == {"lifecycle_neutral"}
    assert all(row["punish_template"] is False for row in feedback)


def test_p5g_pending_running_lifecycle_statuses_are_retry_or_ignore_and_neutral(tmp_path):
    queue = tmp_path / "queue.jsonl"
    results = tmp_path / "results_0001.jsonl"
    rows = [
        _result_row(
            queue_id=f"template_lab_queue_00010{index}",
            simulation_status=status,
            alpha_id="",
            simulation_url=f"https://progress.test/{status}",
            error_type=status,
            error_message=status,
        )
        for index, status in enumerate(
            [
                "still_running_with_progress_url",
                "pending_or_running_with_progress_url",
                "poll_later_pending",
                "poll_later_running",
                "poll_once_pending",
                "poll_once_running",
                "poll_once_incomplete",
                "runtime_timeout_with_progress_url",
            ],
            start=1,
        )
    ]
    _write_jsonl(queue, [_queue_row()])
    _write_jsonl(results, rows)

    result = bridge_cli.build_template_lab_result_bridge_outputs(
        results_glob=str(results),
        queue=queue,
        chunks_glob=str(tmp_path / "missing_chunks_*.jsonl"),
        out_normalized=tmp_path / "normalized.jsonl",
        out_quality_input=tmp_path / "quality_input.jsonl",
        out_quality_results=tmp_path / "quality.jsonl",
        out_submit_review=tmp_path / "submit.jsonl",
        out_rejected=tmp_path / "rejected.jsonl",
        out_timeout=tmp_path / "timeout.jsonl",
        summary_out=tmp_path / "summary.md",
        out_template_feedback=tmp_path / "feedback.jsonl",
        out_template_scorecard=tmp_path / "scorecard.jsonl",
        out_template_active=tmp_path / "active.jsonl",
        out_template_cooldown=tmp_path / "cooldown.jsonl",
        out_template_retired=tmp_path / "retired.jsonl",
        template_feedback_summary_out=tmp_path / "feedback.md",
        run_quality_gate=True,
        run_template_feedback=True,
        dry_run=True,
    )

    decisions = result["quality_gate"]["decisions"]
    assert {row["gate_decision"] for row in decisions} == {"retry_or_ignore"}
    assert "platform_error" not in {row["gate_reason"] for row in decisions}
    assert all(row["is_template_failure"] is False for row in decisions)
    feedback = result["template_feedback"]["feedback_records"]
    assert {row["feedback_signal"] for row in feedback} == {"lifecycle_neutral"}
    assert all(row["punish_template"] is False for row in feedback)


def test_poll_later_failed_is_retry_or_ignore_and_lifecycle_neutral(tmp_path):
    queue = tmp_path / "queue.jsonl"
    results = tmp_path / "results.jsonl"
    _write_jsonl(queue, [_queue_row()])
    _write_jsonl(
        results,
        [
            _result_row(
                alpha_id="",
                simulation_status="poll_later_failed",
                error_type="poll_later_failed",
                error_message="poll_once_failed",
                simulation_url="https://progress.test/poll-later",
                sharpe=None,
                fitness=None,
            )
        ],
    )

    result = bridge_cli.build_template_lab_result_bridge_outputs(
        results_glob=str(results),
        queue=queue,
        chunks_glob=str(tmp_path / "missing_chunks_*.jsonl"),
        out_normalized=tmp_path / "normalized.jsonl",
        out_quality_input=tmp_path / "quality_input.jsonl",
        out_quality_results=tmp_path / "quality.jsonl",
        out_submit_review=tmp_path / "submit.jsonl",
        out_rejected=tmp_path / "rejected.jsonl",
        out_timeout=tmp_path / "timeout.jsonl",
        summary_out=tmp_path / "summary.md",
        out_template_feedback=tmp_path / "feedback.jsonl",
        out_template_scorecard=tmp_path / "scorecard.jsonl",
        out_template_active=tmp_path / "active.jsonl",
        out_template_cooldown=tmp_path / "cooldown.jsonl",
        out_template_retired=tmp_path / "retired.jsonl",
        template_feedback_summary_out=tmp_path / "feedback.md",
        run_quality_gate=True,
        run_template_feedback=True,
        dry_run=True,
    )

    normalized = result["bridge"]["normalized"][0]
    assert normalized["bridge_status"] == BRIDGE_POLL_LATER_FAILED
    assert normalized["normalized_status"] == BRIDGE_POLL_LATER_FAILED
    decision = result["quality_gate"]["decisions"][0]
    assert decision["gate_decision"] == "retry_or_ignore"
    assert decision["gate_reason"] == BRIDGE_POLL_LATER_FAILED
    assert decision["is_template_failure"] is False
    feedback = result["template_feedback"]["feedback_records"][0]
    assert feedback["feedback_signal"] == "lifecycle_neutral"
    assert feedback["punish_template"] is False


def test_one_poll_later_failed_does_not_turn_skipped_limit_rows_failed(tmp_path):
    queue = tmp_path / "queue.jsonl"
    results = tmp_path / "results.jsonl"
    queue_rows = [
        _queue_row(queue_id=f"template_lab_queue_00000{index}", candidate_id=f"cand_{index}", template_id=f"tpl_{index}")
        for index in range(1, 6)
    ]
    result_rows = [
        _result_row(
            queue_id="template_lab_queue_000001",
            alpha_id="",
            simulation_status="poll_later_failed",
            error_type="poll_later_failed",
            error_message="poll_later_failed",
            simulation_url="https://progress.test/1",
            sharpe=None,
            fitness=None,
        )
    ]
    result_rows.extend(
        _result_row(
            queue_id=f"template_lab_queue_00000{index}",
            alpha_id="",
            simulation_status="skipped_limit",
            error_message="max_submit_limit_reached",
            simulation_url="",
            sharpe=None,
            fitness=None,
        )
        for index in range(2, 6)
    )
    _write_jsonl(queue, queue_rows)
    _write_jsonl(results, result_rows)

    result = bridge_cli.build_template_lab_result_bridge_outputs(
        results_glob=str(results),
        queue=queue,
        chunks_glob=str(tmp_path / "missing_chunks_*.jsonl"),
        out_normalized=tmp_path / "normalized.jsonl",
        out_quality_input=tmp_path / "quality_input.jsonl",
        out_quality_results=tmp_path / "quality.jsonl",
        out_submit_review=tmp_path / "submit.jsonl",
        out_rejected=tmp_path / "rejected.jsonl",
        out_timeout=tmp_path / "timeout.jsonl",
        summary_out=tmp_path / "summary.md",
        out_template_feedback=tmp_path / "feedback.jsonl",
        out_template_scorecard=tmp_path / "scorecard.jsonl",
        out_template_active=tmp_path / "active.jsonl",
        out_template_cooldown=tmp_path / "cooldown.jsonl",
        out_template_retired=tmp_path / "retired.jsonl",
        template_feedback_summary_out=tmp_path / "feedback.md",
        run_quality_gate=True,
        run_template_feedback=True,
        dry_run=True,
    )

    distribution = result["bridge"]["summary"]["bridge_status_distribution"]
    assert distribution == {BRIDGE_POLL_LATER_FAILED: 1, BRIDGE_SKIPPED_LIMIT: 4}
    assert result["bridge"]["summary"]["failed_count"] == 0
    assert {row["gate_decision"] for row in result["quality_gate"]["decisions"]} == {"retry_or_ignore", "insufficient_data"}
    feedback_signals = {row["feedback_signal"] for row in result["template_feedback"]["feedback_records"]}
    assert feedback_signals == {"lifecycle_neutral", "insufficient_data_neutral"}
    assert all(row["punish_template"] is False for row in result["template_feedback"]["feedback_records"])


def test_metric_only_template_lab_reject_is_not_template_failure_for_feedback(tmp_path):
    queue = tmp_path / "queue.jsonl"
    results = tmp_path / "results_0001.jsonl"
    _write_jsonl(queue, [_queue_row()])
    _write_jsonl(results, [_result_row()])
    result = bridge_cli.build_template_lab_result_bridge_outputs(
        results_glob=str(results),
        queue=queue,
        chunks_glob=str(tmp_path / "missing_chunks_*.jsonl"),
        out_normalized=tmp_path / "normalized.jsonl",
        out_quality_input=tmp_path / "quality_input.jsonl",
        out_quality_results=tmp_path / "quality.jsonl",
        out_submit_review=tmp_path / "submit.jsonl",
        out_rejected=tmp_path / "rejected.jsonl",
        out_timeout=tmp_path / "timeout.jsonl",
        summary_out=tmp_path / "summary.md",
        run_quality_gate=True,
        run_template_feedback=True,
        dry_run=True,
    )
    decision = result["quality_gate"]["decisions"][0]
    assert decision["gate_decision"] == "quality_reject"
    assert decision["gate_reason"] == "low_sharpe"
    assert decision["is_template_failure"] is False
    feedback = result["template_feedback"]["feedback_records"][0]
    assert feedback["feedback_signal"] == "alpha_negative_signal"
    assert feedback["punish_template"] is False


def test_poll_only_newly_completed_result_remains_simulated_success():
    result = build_template_lab_feedback_bridge(
        results=[_result_row(queue_id="template_lab_queue_000011", alpha_id="XgkdYqwl", sharpe=0.33, fitness=0.1, turnover=0.1756)],
        queue_index={"template_lab_queue_000011": _queue_row(queue_id="template_lab_queue_000011")},
    )
    normalized = result["normalized"][0]
    assert normalized["bridge_status"] == "simulated_success"
    assert normalized["normalized_status"] == "success"
    assert normalized["sharpe"] == 0.33
    assert normalized["fitness"] == 0.1
    assert normalized["turnover"] == 0.1756
    assert result["quality_gate_input"][0]["queue_id"] == "template_lab_queue_000011"


def test_dry_run_writes_no_files(tmp_path):
    queue = tmp_path / "queue.jsonl"
    results = tmp_path / "results_0001.jsonl"
    out_normalized = tmp_path / "normalized.jsonl"
    out_quality = tmp_path / "quality_input.jsonl"
    summary = tmp_path / "summary.md"
    _write_jsonl(queue, [_queue_row()])
    _write_jsonl(results, [_result_row()])
    bridge_cli.build_template_lab_result_bridge_outputs(
        results_glob=str(results),
        queue=queue,
        chunks_glob=str(tmp_path / "missing_chunks_*.jsonl"),
        out_normalized=out_normalized,
        out_quality_input=out_quality,
        out_timeout=tmp_path / "timeout.jsonl",
        summary_out=summary,
        dry_run=True,
    )
    assert not out_normalized.exists()
    assert not out_quality.exists()
    assert not summary.exists()


def test_bridge_missing_glob_does_not_overwrite_outputs_by_default(tmp_path):
    out_normalized = tmp_path / "normalized.jsonl"
    out_quality = tmp_path / "quality_input.jsonl"
    summary = tmp_path / "summary.md"
    out_normalized.write_text("keep\n", encoding="utf-8")
    out_quality.write_text("keep\n", encoding="utf-8")
    summary.write_text("keep\n", encoding="utf-8")

    result = bridge_cli.build_template_lab_result_bridge_outputs(
        results_glob=str(tmp_path / "missing_*.jsonl"),
        queue=tmp_path / "queue.jsonl",
        chunks_glob=str(tmp_path / "missing_chunks_*.jsonl"),
        out_normalized=out_normalized,
        out_quality_input=out_quality,
        summary_out=summary,
        fail_on_empty=True,
        dry_run=False,
    )

    assert result["empty_input_detected"] is True
    assert result["outputs_not_overwritten"] is True
    assert result["exit_code"] == 2
    assert out_normalized.read_text(encoding="utf-8") == "keep\n"
    assert out_quality.read_text(encoding="utf-8") == "keep\n"
    assert summary.read_text(encoding="utf-8") == "keep\n"


def test_bridge_zero_row_file_does_not_overwrite_outputs_by_default(tmp_path):
    results = tmp_path / "results.jsonl"
    results.write_text("", encoding="utf-8")
    summary = tmp_path / "summary.md"
    summary.write_text("keep\n", encoding="utf-8")

    result = bridge_cli.build_template_lab_result_bridge_outputs(
        results_glob=str(results),
        queue=tmp_path / "queue.jsonl",
        chunks_glob=str(tmp_path / "missing_chunks_*.jsonl"),
        summary_out=summary,
        dry_run=False,
    )

    assert result["empty_input_detected"] is True
    assert result["outputs_not_overwritten"] is True
    assert summary.read_text(encoding="utf-8") == "keep\n"


def test_bridge_allows_empty_output_only_with_explicit_flag(tmp_path):
    results = tmp_path / "results.jsonl"
    results.write_text("", encoding="utf-8")
    out_normalized = tmp_path / "normalized.jsonl"
    summary = tmp_path / "summary.md"

    result = bridge_cli.build_template_lab_result_bridge_outputs(
        results_glob=str(results),
        queue=tmp_path / "queue.jsonl",
        chunks_glob=str(tmp_path / "missing_chunks_*.jsonl"),
        out_normalized=out_normalized,
        summary_out=summary,
        allow_empty_output=True,
        dry_run=False,
    )

    assert result["empty_input_detected"] is True
    assert result["outputs_not_overwritten"] is False
    assert out_normalized.exists()
    assert summary.exists()


def test_real_run_writes_bridge_sidecar_files(tmp_path):
    queue = tmp_path / "queue.jsonl"
    results = tmp_path / "results_0001.jsonl"
    out_normalized = tmp_path / "normalized.jsonl"
    out_quality = tmp_path / "quality_input.jsonl"
    summary = tmp_path / "summary.md"
    _write_jsonl(queue, [_queue_row()])
    _write_jsonl(results, [_result_row()])
    bridge_cli.build_template_lab_result_bridge_outputs(
        results_glob=str(results),
        queue=queue,
        chunks_glob=str(tmp_path / "missing_chunks_*.jsonl"),
        out_normalized=out_normalized,
        out_quality_input=out_quality,
        out_timeout=tmp_path / "timeout.jsonl",
        summary_out=summary,
    )
    assert len(_read_jsonl(out_normalized)) == 1
    assert len(_read_jsonl(out_quality)) == 1
    assert "Submit Alpha remains manual" in summary.read_text(encoding="utf-8")


def test_load_template_lab_queue_index_prefers_first_queue_row(tmp_path):
    queue = tmp_path / "queue.jsonl"
    chunk = tmp_path / "chunk_0001.jsonl"
    _write_jsonl(queue, [_queue_row(template_id="from_queue")])
    _write_jsonl(chunk, [_queue_row(template_id="from_chunk")])
    index = load_template_lab_queue_index(queue, str(chunk))
    assert index["template_lab_queue_000001"]["template_id"] == "from_queue"


def test_balanced_queue_metadata_is_recovered_by_queue_id(tmp_path, monkeypatch):
    memory = tmp_path / "generation_two" / "memory"
    balanced_chunks = memory / "template_lab_balanced_chunks"
    smoke_chunks = memory / "template_lab_smoke_chunks"
    balanced_chunks.mkdir(parents=True)
    smoke_chunks.mkdir(parents=True)
    row = _queue_row(
        queue_id="template_lab_queue_000185",
        candidate_id="balanced_candidate_185",
        template_id="balanced_template_185",
        template_signature="balanced_sig_185",
        economic_theme="balanced_theme",
        economic_rationale="balanced rationale",
        generation_mode="balanced",
        field_family="price_volume",
        operator_family=["rank", "ts_mean"],
        balanced_rank=1,
        balanced_priority_score=91.5,
        control_group_tag="balanced_control",
        preflight_status="safe_to_simulate",
    )
    _write_jsonl(memory / "template_lab_balanced_queue.jsonl", [row])
    _write_jsonl(balanced_chunks / "template_lab_balanced_chunk_0001.jsonl", [row])
    _write_jsonl(memory / "template_lab_simulation_queue.jsonl", [])
    _write_jsonl(smoke_chunks / "template_lab_smoke_chunk_0001.jsonl", [])
    monkeypatch.chdir(tmp_path)

    index = load_template_lab_queue_index(tmp_path / "missing_queue.jsonl", str(tmp_path / "missing_chunks_*.jsonl"))
    enriched = enrich_result_with_queue_metadata(
        _result_row(queue_id="template_lab_queue_000185", candidate_id=None, template_id=None),
        index,
    )
    normalized = normalize_template_lab_result(enriched)

    assert normalized["candidate_id"] == "balanced_candidate_185"
    assert normalized["template_id"] == "balanced_template_185"
    assert normalized["template_signature"] == "balanced_sig_185"
    assert normalized["economic_theme"] == "balanced_theme"
    assert normalized["economic_rationale"] == "balanced rationale"
    assert normalized["generation_mode"] == "balanced"
    assert normalized["field_family"] == "price_volume"
    assert normalized["operator_family"] == ["rank", "ts_mean"]
    assert normalized["balanced_rank"] == 1.0
    assert normalized["balanced_priority_score"] == 91.5
    assert normalized["control_group_tag"] == "balanced_control"
    assert normalized["preflight_status"] == "safe_to_simulate"


def test_no_worldquant_api_gui_templategenerator_ollama_openai_imports():
    sources = [
        inspect.getsource(bridge),
        Path(bridge_cli.__file__).read_text(encoding="utf-8"),
    ]
    for source in sources:
        import_lines = [line for line in source.splitlines() if line.lstrip().startswith("import ") or line.lstrip().startswith("from ")]
        imports = "\n".join(import_lines).lower()
        assert "templategenerator" not in imports
        assert "template_generator" not in imports
        assert "ollama" not in imports
        assert "openai" not in imports
        assert "gui" not in imports
        assert "requests" not in imports
        assert "sqlite3" not in imports
        assert "api.worldquantbrain.com" not in source


def test_no_submit_alpha_endpoint_string():
    sources = [
        inspect.getsource(bridge),
        Path(bridge_cli.__file__).read_text(encoding="utf-8"),
    ]
    forbidden = ["/submit_alpha", "/submit-alpha", "submitAlpha", "submit_alpha("]
    for source in sources:
        for token in forbidden:
            assert token not in source


def test_failed_without_retry_permission_maps_to_blocked_by_retry_policy_and_neutral(tmp_path):
    queue = tmp_path / "queue.jsonl"
    results = tmp_path / "results_0001.jsonl"
    _write_jsonl(queue, [_queue_row()])
    _write_jsonl(
        results,
        [
            _result_row(
                alpha_id="",
                simulation_status="failed_without_retry_permission",
                error_type="blocked_by_retry_policy",
                error_message="failed_without_retry_permission",
            )
        ],
    )

    result = bridge_cli.build_template_lab_result_bridge_outputs(
        results_glob=str(results),
        queue=queue,
        chunks_glob=str(tmp_path / "missing_chunks_*.jsonl"),
        out_normalized=tmp_path / "normalized.jsonl",
        out_quality_input=tmp_path / "quality_input.jsonl",
        out_quality_results=tmp_path / "quality.jsonl",
        out_submit_review=tmp_path / "submit.jsonl",
        out_rejected=tmp_path / "rejected.jsonl",
        out_timeout=tmp_path / "timeout.jsonl",
        summary_out=tmp_path / "summary.md",
        out_template_feedback=tmp_path / "feedback.jsonl",
        out_template_scorecard=tmp_path / "scorecard.jsonl",
        out_template_active=tmp_path / "active.jsonl",
        out_template_cooldown=tmp_path / "cooldown.jsonl",
        out_template_retired=tmp_path / "retired.jsonl",
        template_feedback_summary_out=tmp_path / "feedback.md",
        run_quality_gate=True,
        run_template_feedback=True,
        dry_run=True,
    )

    normalized = result["bridge"]["normalized"][0]
    assert classify_template_lab_result(_result_row(simulation_status="failed_without_retry_permission", alpha_id="")) == BRIDGE_BLOCKED_BY_RETRY_POLICY
    assert normalized["bridge_status"] == BRIDGE_BLOCKED_BY_RETRY_POLICY
    decision = result["quality_gate"]["decisions"][0]
    assert decision["gate_decision"] == "retry_or_ignore"
    assert decision["gate_reason"] == BRIDGE_BLOCKED_BY_RETRY_POLICY
    assert decision["is_template_failure"] is False
    feedback = result["template_feedback"]["feedback_records"][0]
    assert feedback["feedback_signal"] == "lifecycle_neutral"
    assert feedback["punish_template"] is False
