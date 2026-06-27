from __future__ import annotations

import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "generation_two" / "core"
TOOLS_DIR = ROOT / "generation_two" / "tools"
for module_path in (str(CORE_DIR), str(TOOLS_DIR)):
    if module_path not in sys.path:
        sys.path.insert(0, module_path)

import build_template_lab_dashboard as dashboard_cli
from template_lab_dashboard import (
    build_template_lab_dashboard,
    parse_expression_fields,
    parse_expression_transforms,
    render_markdown_dashboard,
    write_dashboard_outputs,
)


def _write_jsonl(path: Path, rows: list[dict], *, malformed: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(row) for row in rows]
    if malformed:
        lines.insert(1, "{not-json")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _dirs(tmp_path: Path) -> dict[str, Path]:
    return {
        "results_dir": tmp_path / "memory" / "template_lab_simulation_results",
        "reports_dir": tmp_path / "reports",
        "chunks_dir": tmp_path / "memory" / "template_lab_balanced_chunks",
        "balanced_queue": tmp_path / "memory" / "template_lab_balanced_queue.jsonl",
        "auto_loop_state": tmp_path / "memory" / "template_lab_auto_loop_state.json",
        "auto_loop_summary": tmp_path / "reports" / "template_lab_auto_loop_summary.md",
    }


def _queue_row(queue_id: str, expression: str, template_id: str = "tpl_a", chunk_id: str = "balanced_0001") -> dict:
    return {
        "queue_id": queue_id,
        "candidate_id": f"candidate_{queue_id[-3:]}",
        "template_id": template_id,
        "expression": expression,
        "chunk_id": chunk_id,
    }


def _success_row(queue_id: str, **overrides) -> dict:
    row = {
        "queue_id": queue_id,
        "candidate_id": f"candidate_{queue_id[-3:]}",
        "template_id": "tpl_a",
        "expression": "rank(ts_delta(anl10_cpsnormal_increase_fy1,5))",
        "simulation_status": "simulation_succeeded",
        "alpha_id": f"alpha_{queue_id[-3:]}",
        "sharpe": 0.42,
        "fitness": 0.1,
        "returns": 0.0867,
        "turnover": 0.2,
        "drawdown": 0.1,
        "margin": 0.001,
        "long_count": 11,
        "short_count": 12,
    }
    row.update(overrides)
    return row


def _build(tmp_path: Path, **overrides):
    dirs = _dirs(tmp_path)
    values = {
        **dirs,
        "min_evidence": 2,
        "generated_at": "2026-01-01T00:00:00+00:00",
    }
    values.update(overrides)
    return build_template_lab_dashboard(**values)


def test_dashboard_reads_multiple_jsonl_files_and_deduplicates_queue_ids(tmp_path):
    dirs = _dirs(tmp_path)
    _write_jsonl(dirs["balanced_queue"], [_queue_row("q1", "rank(close)")])
    _write_jsonl(dirs["results_dir"] / "template_lab_poll_only_results_chunk_balanced_0001_p5h.jsonl", [_success_row("q1", sharpe=0.2)])
    _write_jsonl(
        dirs["results_dir"] / "template_lab_submit_only_results_chunk_balanced_0001_p5h.jsonl",
        [_success_row("q1", simulation_status="skipped_limit", alpha_id="", sharpe=None, fitness=None, returns=None, turnover=None, drawdown=None)],
    )

    dashboard = _build(tmp_path)

    assert dashboard["executive_summary"]["total_unique_queue_ids_observed"] == 1
    assert len(dashboard["global_results"]) == 1
    assert dashboard["global_results"][0]["sharpe"] == 0.2


def test_metric_bearing_success_beats_null_existing_success_skipped(tmp_path):
    dirs = _dirs(tmp_path)
    _write_jsonl(dirs["balanced_queue"], [_queue_row("q357", "rank(ts_delta(anl10_cpsnormal_increase_fy1,5))")])
    _write_jsonl(
        dirs["results_dir"] / "template_lab_poll_only_results_chunk_balanced_0002_p5h.jsonl",
        [
            _success_row("q357", alpha_id="d5dL53XJ", sharpe=0.42),
            _success_row(
                "q357",
                simulation_status="skipped_existing_success",
                alpha_id="d5dL53XJ",
                sharpe=None,
                fitness=None,
                returns=None,
                turnover=None,
                drawdown=None,
            ),
        ],
    )

    dashboard = _build(tmp_path)
    row = dashboard["global_results"][0]

    assert row["bridge_status"] == "simulated_success"
    assert row["sharpe"] == 0.42
    assert dashboard["risk_hygiene"]["rows_with_alpha_id_but_missing_metrics"] == 0


def test_existing_success_skipped_with_metrics_is_not_duplicate_simulation(tmp_path):
    dirs = _dirs(tmp_path)
    _write_jsonl(dirs["balanced_queue"], [_queue_row("q210", "rank(close)")])
    _write_jsonl(
        dirs["results_dir"] / "template_lab_poll_only_results_chunk_balanced_0003_p5h.jsonl",
        [
            _success_row(
                "q210",
                simulation_status="skipped_existing_success_with_metrics",
                bridge_status="existing_success_skipped_with_metrics",
                alpha_id="58M7P0d6",
                sharpe=0.09,
            )
        ],
    )

    dashboard = _build(tmp_path)

    assert dashboard["executive_summary"]["existing_success_count"] == 1
    assert dashboard["executive_summary"]["simulation_successes"] == 0
    assert dashboard["global_results"][0]["bridge_status"] == "existing_success_skipped_with_metrics"


def test_contaminated_rows_are_excluded_from_dashboard_totals(tmp_path):
    dirs = _dirs(tmp_path)
    _write_jsonl(dirs["balanced_queue"], [_queue_row("q210", "rank(close)")])
    _write_jsonl(dirs["results_dir"] / "template_lab_poll_only_results_chunk_balanced_0003_p5h.jsonl", [_success_row("q210", expression="rank(close)", alpha_id="bad_alpha")])
    trusted = tmp_path / "memory" / "template_lab_trusted_result_index.json"
    quarantine = tmp_path / "memory" / "template_lab_collision_quarantine.json"
    trusted.write_text(
        json.dumps(
            {
                "schema_version": "p9d_v1",
                "provenance_audit_loaded": True,
                "trusted_queue_ids": [],
                "trusted_expression_hashes": [],
                "trusted_alpha_ids": [],
                "untrusted_queue_ids": ["q210"],
                "untrusted_expression_hashes": [],
                "trusted_for_duplicate_exclusion": [],
                "excluded_from_duplicate_exclusion": [],
            }
        ),
        encoding="utf-8",
    )
    quarantine.write_text(json.dumps({"contaminated_result_rows": [{"queue_id": "q210"}], "contaminated_queue_ids": ["q210"]}), encoding="utf-8")

    dashboard = _build(tmp_path, trusted_result_index=trusted, collision_quarantine=quarantine)

    assert dashboard["global_results"] == []
    assert dashboard["executive_summary"]["untrusted_rows_excluded"] == 1
    assert dashboard["executive_summary"]["collision_contaminated_rows"] == 1


def test_expression_only_collision_does_not_merge_queue_ids(tmp_path):
    dirs = _dirs(tmp_path)
    expression = "rank(ts_delta(anl10_cpsnormal_increase_fy1,5))"
    _write_jsonl(dirs["balanced_queue"], [_queue_row("q302", expression), _queue_row("q357", expression)])
    _write_jsonl(
        dirs["results_dir"] / "template_lab_poll_only_results_chunk_balanced_0002_p5h.jsonl",
        [
            _success_row("q357", alpha_id="d5dL53XJ", sharpe=0.42),
            {
                "queue_id": "q302",
                "candidate_id": "candidate_302",
                "template_id": "tpl_a",
                "expression": expression,
                "simulation_status": "poll_once_pending",
                "simulation_url": "https://example.invalid/simulations/local",
            },
        ],
    )

    dashboard = _build(tmp_path)
    by_queue = {row["queue_id"]: row for row in dashboard["global_results"]}

    assert set(by_queue) == {"q302", "q357"}
    assert by_queue["q302"]["alpha_id"] == ""
    assert by_queue["q302"]["bridge_status"] == "pending_or_running_with_progress_url"
    assert dashboard["risk_hygiene"]["expression_only_collision_warnings"] == 1


def test_field_and_transform_parsing_extracts_expected_tokens():
    expression = "rank(ts_mean(ts_delta(anl10_cpsnormal_increase_fy1,5),20)) + ts_zscore(adv20,10)"

    assert parse_expression_fields(expression) == ["anl10_cpsnormal_increase_fy1", "adv20"]
    assert parse_expression_transforms(expression) == ["rank", "ts_mean", "ts_delta", "ts_zscore"]


def test_template_leaderboard_computes_mean_and_max_metrics(tmp_path):
    dirs = _dirs(tmp_path)
    _write_jsonl(
        dirs["balanced_queue"],
        [_queue_row("q1", "rank(close)", "tpl_signal"), _queue_row("q2", "rank(returns)", "tpl_signal")],
    )
    _write_jsonl(
        dirs["results_dir"] / "template_lab_poll_only_results_chunk_balanced_0001_p5h.jsonl",
        [_success_row("q1", template_id="tpl_signal", sharpe=0.2, fitness=0.1), _success_row("q2", template_id="tpl_signal", sharpe=0.8, fitness=0.3)],
    )

    dashboard = _build(tmp_path)
    template = dashboard["template_leaderboard"][0]

    assert template["template_id"] == "tpl_signal"
    assert template["mean_sharpe"] == 0.5
    assert template["max_sharpe"] == 0.8
    assert template["mean_fitness"] == 0.2


def test_submit_review_rows_trigger_stop_recommendation(tmp_path):
    dirs = _dirs(tmp_path)
    _write_jsonl(dirs["balanced_queue"], [_queue_row("q1", "rank(close)")])
    _write_jsonl(dirs["results_dir"] / "template_lab_poll_only_results_chunk_balanced_0001_p5h.jsonl", [_success_row("q1", sharpe=1.5, fitness=1.2)])
    _write_jsonl(dirs["results_dir"] / "template_lab_quality_gate_results_chunk_balanced_0001_p5h.jsonl", [{"queue_id": "q1", "gate_decision": "submit_review", "gate_reason": "passed_hard_gate"}])

    dashboard = _build(tmp_path)

    assert dashboard["recommendation"]["mode"] == "STOP"
    assert dashboard["executive_summary"]["submit_review_count"] == 1


def test_unknown_review_rows_trigger_stop_recommendation(tmp_path):
    dirs = _dirs(tmp_path)
    _write_jsonl(dirs["balanced_queue"], [_queue_row("q1", "rank(close)")])
    _write_jsonl(dirs["results_dir"] / "template_lab_poll_only_results_chunk_balanced_0001_p5h.jsonl", [_success_row("q1")])
    _write_jsonl(dirs["results_dir"] / "template_lab_quality_gate_results_chunk_balanced_0001_p5h.jsonl", [{"queue_id": "q1", "gate_decision": "unknown_review", "gate_reason": "unsupported_status"}])

    dashboard = _build(tmp_path)

    assert dashboard["recommendation"]["mode"] == "STOP"
    assert dashboard["executive_summary"]["unknown_review_count"] == 1


def test_pending_only_rows_trigger_continue_polling_recommendation(tmp_path):
    dirs = _dirs(tmp_path)
    _write_jsonl(dirs["balanced_queue"], [_queue_row("q1", "rank(close)")])
    _write_jsonl(
        dirs["results_dir"] / "template_lab_poll_only_results_chunk_balanced_0001_p5h.jsonl",
        [{"queue_id": "q1", "template_id": "tpl_a", "expression": "rank(close)", "simulation_status": "poll_once_pending", "simulation_url": "https://example.invalid/simulations/local"}],
    )

    dashboard = _build(tmp_path)

    assert dashboard["recommendation"]["mode"] == "CONTINUE"
    assert "polling" in dashboard["recommendation"]["action"]
    assert dashboard["executive_summary"]["pending_count"] == 1


def test_low_sharpe_rows_produce_quality_reject_summary(tmp_path):
    dirs = _dirs(tmp_path)
    _write_jsonl(dirs["balanced_queue"], [_queue_row("q1", "rank(close)")])
    _write_jsonl(dirs["results_dir"] / "template_lab_poll_only_results_chunk_balanced_0001_p5h.jsonl", [_success_row("q1", sharpe=0.42)])

    dashboard = _build(tmp_path)

    assert dashboard["executive_summary"]["quality_reject_count"] == 1
    assert dashboard["global_results"][0]["quality_reason"] == "low_sharpe"


def test_malformed_json_row_is_skipped_and_counted(tmp_path):
    dirs = _dirs(tmp_path)
    _write_jsonl(dirs["balanced_queue"], [_queue_row("q1", "rank(close)")])
    _write_jsonl(dirs["results_dir"] / "template_lab_poll_only_results_chunk_balanced_0001_p5h.jsonl", [_success_row("q1")], malformed=True)

    dashboard = _build(tmp_path)

    assert dashboard["input_status"]["malformed_lines"] == 1
    assert len(dashboard["global_results"]) == 1


def test_outputs_are_written_as_markdown_json_and_csv(tmp_path):
    dirs = _dirs(tmp_path)
    _write_jsonl(dirs["balanced_queue"], [_queue_row("q1", "rank(close)")])
    _write_jsonl(dirs["results_dir"] / "template_lab_poll_only_results_chunk_balanced_0001_p5h.jsonl", [_success_row("q1")])

    dashboard = _build(tmp_path)
    outputs = write_dashboard_outputs(
        dashboard,
        out_md=tmp_path / "reports" / "dashboard.md",
        out_json=tmp_path / "memory" / "dashboard.json",
        out_global_csv=tmp_path / "memory" / "global.csv",
        out_template_csv=tmp_path / "memory" / "template.csv",
        out_field_csv=tmp_path / "memory" / "field.csv",
        out_transform_csv=tmp_path / "memory" / "transform.csv",
    )

    assert Path(outputs["markdown"]).exists()
    assert Path(outputs["json"]).exists()
    assert Path(outputs["global_csv"]).read_text(encoding="utf-8").startswith("queue_id,chunk_id")
    assert "Template Lab Mining Dashboard" in render_markdown_dashboard(dashboard)


def test_dashboard_tool_does_not_import_api_or_submit_alpha_behavior():
    core_source = (ROOT / "generation_two" / "core" / "template_lab_dashboard.py").read_text(encoding="utf-8")
    tool_source = (ROOT / "generation_two" / "tools" / "build_template_lab_dashboard.py").read_text(encoding="utf-8")
    combined = core_source + "\n" + tool_source

    assert "WorldQuantBrain" not in combined
    assert "BrainClient" not in combined
    assert "import run_template_lab_batch_cycle" not in combined
    assert "from run_template_lab_batch_cycle" not in combined
    assert "run_template_lab_simulation_stateful" not in combined
    assert "/alphas" not in combined
    assert "/submit" not in combined
    assert not hasattr(dashboard_cli, "run_template_lab_batch_cycle")
