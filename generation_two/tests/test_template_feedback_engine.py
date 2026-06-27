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

import template_feedback_engine
import build_template_feedback as feedback_cli
from template_feedback_engine import (
    ALPHA_NEGATIVE_SIGNAL,
    INSUFFICIENT_DATA_NEUTRAL,
    LIFECYCLE_NEUTRAL,
    POSITIVE_SIGNAL,
    TEMPLATE_NEGATIVE_SIGNAL,
    aggregate_template_feedback,
    assign_template_status,
    build_template_feedback,
    classify_template_feedback,
    compute_template_score,
)


def _quality_row(**overrides):
    row = {
        "schema_version": "2.0",
        "result_id": "res_001",
        "candidate_hash": "candh_001",
        "expression_hash": "expr_001",
        "family_hash": "family_001",
        "alpha_id": "alpha_001",
        "expression": "rank(ts_zscore(anl10_cpsnormal_increase_fy1, 20))",
        "normalized_status": "success",
        "gate_decision": "submit_review",
        "gate_reason": "passed_hard_gate",
        "is_template_failure": False,
        "is_retryable_lifecycle_failure": False,
        "hard_gate_passed": True,
        "quality_score": 0.82,
        "failed_checks": [],
        "warnings": [],
        "original_record": {
            "result_id": "res_001",
            "queue_id": "queue_001",
            "candidate_id": "candidate_001",
            "template_id": "tpl_good",
            "expression": "rank(ts_zscore(anl10_cpsnormal_increase_fy1, 20))",
            "normalized_expression": "rank(ts_zscore(anl10_cpsnormal_increase_fy1,20))",
            "alpha_id": "alpha_001",
            "sharpe": 1.8,
            "fitness": 1.2,
            "returns": 0.12,
            "turnover": 0.25,
            "drawdown": 0.04,
            "error_type": "",
            "error_message": "",
            "source_file": "synthetic_quality_gate.jsonl",
            "created_at": "2026-05-21T00:00:00Z",
        },
    }
    original_updates = overrides.pop("original_record", None)
    row.update(overrides)
    if original_updates:
        row["original_record"].update(original_updates)
    return row


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_submit_review_produces_positive_signal_and_boosts_score():
    feedback = classify_template_feedback(_quality_row())
    assert feedback.feedback_signal == POSITIVE_SIGNAL
    assert feedback.punish_template is False

    _, scorecards = aggregate_template_feedback([_quality_row()])
    scorecard = scorecards[0]
    assert scorecard["positive_signal_count"] == 1
    assert scorecard["template_score"] > 50


def test_quality_reject_with_template_failure_punishes_template():
    row = _quality_row(
        gate_decision="quality_reject",
        gate_reason="critical_check_fail",
        normalized_status="critical_check_fail",
        is_template_failure=True,
    )
    feedback = classify_template_feedback(row)
    assert feedback.feedback_signal == TEMPLATE_NEGATIVE_SIGNAL
    assert feedback.punish_template is True


def test_fastexpr_operator_syntax_error_punishes_template():
    row = _quality_row(
        gate_decision="quality_reject",
        gate_reason="fastexpr_error_like_unknown",
        normalized_status="unknown",
        is_template_failure=False,
        original_record={"error_type": "FASTEXPR", "error_message": "invalid operator parse error"},
    )
    feedback = classify_template_feedback(row)
    assert feedback.feedback_signal == TEMPLATE_NEGATIVE_SIGNAL
    assert feedback.punish_template is True


def test_metric_quality_reject_without_template_failure_is_alpha_negative():
    row = _quality_row(
        gate_decision="quality_reject",
        gate_reason="missing_alpha_id",
        alpha_id=None,
        is_template_failure=False,
        original_record={"alpha_id": None},
    )
    feedback = classify_template_feedback(row)
    assert feedback.feedback_signal == ALPHA_NEGATIVE_SIGNAL
    assert feedback.punish_template is False


def test_timeout_rate_platform_api_are_lifecycle_neutral_and_do_not_punish():
    for status in ["timeout", "rate_limited", "platform_error", "api_error"]:
        row = _quality_row(
            gate_decision="retry_or_ignore",
            gate_reason=status,
            normalized_status=status,
            alpha_id=None,
            is_template_failure=False,
            original_record={"alpha_id": None, "error_type": status, "error_message": status},
        )
        feedback = classify_template_feedback(row)
        assert feedback.feedback_signal == LIFECYCLE_NEUTRAL
        assert feedback.punish_template is False

    _, scorecards = aggregate_template_feedback(
        [
            _quality_row(
                gate_decision="retry_or_ignore",
                gate_reason="timeout",
                normalized_status="timeout",
                alpha_id=None,
                original_record={"alpha_id": None, "error_type": "timeout"},
            )
        ]
    )
    assert scorecards[0]["template_score"] == 50


def test_insufficient_data_not_simulated_does_not_punish_template():
    row = _quality_row(
        gate_decision="insufficient_data",
        gate_reason="not_simulated",
        normalized_status="unknown",
        alpha_id=None,
        original_record={
            "alpha_id": None,
            "simulation_status": "skipped_max_batch_size",
            "error_message": "not_selected_due_to_max_batch_size",
            "sharpe": None,
            "fitness": None,
        },
    )
    feedback = classify_template_feedback(row)
    assert feedback.feedback_signal == INSUFFICIENT_DATA_NEUTRAL
    assert feedback.punish_template is False


def test_p1c_skipped_rows_become_insufficient_evidence_not_cooldown_or_retired():
    rows = [
        _quality_row(
            result_id=f"res_skip_{index}",
            gate_decision="insufficient_data",
            gate_reason="not_simulated",
            normalized_status="unknown",
            alpha_id=None,
            original_record={
                "template_id": "tpl_skipped",
                "alpha_id": None,
                "simulation_status": status,
                "error_message": message,
                "sharpe": None,
                "fitness": None,
            },
        )
        for index, (status, message) in enumerate(
            [
                ("skipped_after_stop", "stopped_on_error_count"),
                ("skipped_max_batch_size", "not_selected_due_to_max_batch_size"),
            ]
        )
    ]
    result = build_template_feedback(rows)
    scorecard = result["scorecards"][0]
    assert scorecard["template_status"] == "insufficient_evidence"
    assert scorecard["template_negative_signal_count"] == 0
    assert scorecard["template_score"] == 50


def test_positive_template_becomes_active():
    rows = [
        _quality_row(result_id="res_good_1", original_record={"template_id": "tpl_active", "fitness": 1.2, "sharpe": 1.8}),
        _quality_row(result_id="res_good_2", original_record={"template_id": "tpl_active", "fitness": 1.1, "sharpe": 1.7}),
    ]
    result = build_template_feedback(rows)
    assert result["scorecards"][0]["template_status"] == "active"


def test_limited_evidence_positive_template_becomes_experimental():
    result = build_template_feedback([_quality_row(original_record={"template_id": "tpl_experimental"})])
    assert result["scorecards"][0]["template_status"] == "experimental"


def test_repeated_structural_failures_become_retired():
    rows = [
        _quality_row(
            result_id=f"res_bad_{index}",
            gate_decision="quality_reject",
            gate_reason="fastexpr_error",
            normalized_status="fastexpr_error",
            is_template_failure=True,
            original_record={"template_id": "tpl_bad", "error_type": "FASTEXPR", "error_message": "compile error"},
        )
        for index in range(3)
    ]
    result = build_template_feedback(rows)
    assert result["scorecards"][0]["template_status"] == "retired"


def test_dry_run_writes_no_files(tmp_path):
    input_path = tmp_path / "quality.jsonl"
    output_feedback = tmp_path / "feedback.jsonl"
    output_scorecard = tmp_path / "scorecard.jsonl"
    output_active = tmp_path / "active.jsonl"
    output_cooldown = tmp_path / "cooldown.jsonl"
    output_retired = tmp_path / "retired.jsonl"
    summary = tmp_path / "summary.md"
    _write_jsonl(input_path, [_quality_row()])

    result = feedback_cli.build_template_feedback_outputs(
        quality_gate_results=input_path,
        normalized_results=tmp_path / "missing_normalized.jsonl",
        queue=tmp_path / "missing_queue.jsonl",
        chunks_glob=str(tmp_path / "missing_chunks_*.jsonl"),
        out_feedback=output_feedback,
        out_scorecard=output_scorecard,
        out_active=output_active,
        out_cooldown=output_cooldown,
        out_retired=output_retired,
        summary_out=summary,
        dry_run=True,
    )

    assert result["summary"]["total_rows_read"] == 1
    for path in [output_feedback, output_scorecard, output_active, output_cooldown, output_retired, summary]:
        assert not path.exists()


def test_real_run_writes_sidecar_files_to_temp_paths(tmp_path):
    input_path = tmp_path / "quality.jsonl"
    output_feedback = tmp_path / "feedback.jsonl"
    output_scorecard = tmp_path / "scorecard.jsonl"
    output_active = tmp_path / "active.jsonl"
    output_cooldown = tmp_path / "cooldown.jsonl"
    output_retired = tmp_path / "retired.jsonl"
    summary = tmp_path / "summary.md"
    _write_jsonl(input_path, [_quality_row()])

    feedback_cli.build_template_feedback_outputs(
        quality_gate_results=input_path,
        normalized_results=tmp_path / "missing_normalized.jsonl",
        queue=tmp_path / "missing_queue.jsonl",
        chunks_glob=str(tmp_path / "missing_chunks_*.jsonl"),
        out_feedback=output_feedback,
        out_scorecard=output_scorecard,
        out_active=output_active,
        out_cooldown=output_cooldown,
        out_retired=output_retired,
        summary_out=summary,
    )

    assert len(_read_jsonl(output_feedback)) == 1
    assert len(_read_jsonl(output_scorecard)) == 1
    assert output_active.exists()
    assert output_cooldown.exists()
    assert output_retired.exists()
    assert "Submit Alpha remains manual" in summary.read_text(encoding="utf-8")


def test_deterministic_scoring():
    rows = [_quality_row(), _quality_row(result_id="res_002", original_record={"template_id": "tpl_good"})]
    first = build_template_feedback(rows)["scorecards"][0]
    second = build_template_feedback(rows)["scorecards"][0]
    assert first["template_score"] == second["template_score"]
    assert first["confidence_score"] == second["confidence_score"]
    assert compute_template_score(first) == compute_template_score(second)
    assert assign_template_status(first) == assign_template_status(second)


def test_no_worldquant_api_gui_templategenerator_ollama_imports():
    sources = [
        inspect.getsource(template_feedback_engine),
        Path(feedback_cli.__file__).read_text(encoding="utf-8"),
    ]
    for source in sources:
        import_lines = [line for line in source.splitlines() if line.startswith("import ") or line.startswith("from ")]
        imports = "\n".join(import_lines).lower()
        assert "templategenerator" not in imports
        assert "template_generator" not in imports
        assert "ollama" not in imports
        assert "gui" not in imports
        assert "requests" not in imports
        assert "sqlite3" not in imports
        assert "api.worldquantbrain.com" not in source


def test_no_submit_alpha_endpoint_string():
    sources = [
        inspect.getsource(template_feedback_engine),
        Path(feedback_cli.__file__).read_text(encoding="utf-8"),
    ]
    forbidden = ["/submit_alpha", "/submit-alpha", "submitAlpha", "submit_alpha("]
    for source in sources:
        for token in forbidden:
            assert token not in source
