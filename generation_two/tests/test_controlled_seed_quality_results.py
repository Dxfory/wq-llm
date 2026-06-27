import json
from pathlib import Path
import subprocess
import sys

from generation_two.tools.compare_controlled_seed_quality_results import (
    compare_controlled_results,
    render_markdown,
    write_json,
    write_text,
)
from generation_two.tools.import_controlled_seed_quality_results import (
    import_controlled_results,
    write_jsonl,
)


def _write_jsonl(path, records, extra_lines=None):
    lines = [json.dumps(record) for record in records]
    if extra_lines:
        lines.extend(extra_lines)
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _controlled_result(**overrides):
    record = {
        "safe_queue_id": "seed_quality_safe_queue_0009",
        "queue_id": "controlled_simulation_queue_0009",
        "source_alpha_id": "baseline_alpha",
        "expression": "ts_rank(mdl140_qes_sinc_comp, 20)",
        "alpha_id": "variant_alpha",
        "simulation_status": "simulation_succeeded",
        "sharpe": -0.33,
        "fitness": -0.06,
        "returns": -0.0224,
        "turnover": 0.6549,
        "drawdown": 0.2919,
        "margin": -0.000068,
        "long_count": 1138,
        "short_count": 1123,
        "error_message": "",
        "raw_result_summary": {"success": True, "error_classification": "", "has_checks": True},
        "submitted_alpha": False,
        "auto_submit_allowed": False,
    }
    record.update(overrides)
    return record


def _timeout_result(**overrides):
    record = _controlled_result(
        safe_queue_id="seed_quality_safe_queue_0005",
        queue_id="controlled_simulation_queue_0005",
        source_alpha_id="timeout_alpha",
        expression="ts_min(mdl140_qes_sinc_neut, 10)",
        alpha_id="",
        simulation_status="simulation_failed",
        sharpe=0.0,
        fitness=0.0,
        returns=0.0,
        turnover=0.0,
        drawdown=0.0,
        margin=0.0,
        long_count=0,
        short_count=0,
        error_message="simulation_stale_timeout",
        raw_result_summary={"success": False, "error_classification": "simulation_stale_timeout"},
    )
    record.update(overrides)
    return record


def test_import_normalizes_completed_and_timeout_rows(tmp_path):
    controlled = tmp_path / "controlled_results.jsonl"
    _write_jsonl(controlled, [_timeout_result(), _controlled_result()], extra_lines=["{bad", "[]"])

    records, summary = import_controlled_results(controlled_results_path=controlled, seed=42)

    assert summary["input_file_status"]["controlled_results"]["malformed_lines"] == 2
    assert summary["completed_count"] == 1
    assert summary["timeout_count"] == 1
    timeout = next(record for record in records if record["safe_queue_id"] == "seed_quality_safe_queue_0005")
    completed = next(record for record in records if record["safe_queue_id"] == "seed_quality_safe_queue_0009")
    assert timeout["result_status"] == "retry_later_once"
    assert timeout["retry_recommendation"] == "retry_once"
    assert timeout["retry_limit"] == 1
    assert timeout["metrics"]["sharpe"] is None
    assert timeout["metrics"]["fitness"] is None
    assert completed["result_status"] == "completed"
    assert completed["is_completed"] is True
    assert completed["metrics"]["sharpe"] == -0.33
    assert completed["raw_result_summary"]["success"] is True
    assert completed["created_at"] == "1970-01-01T00:00:00+00:00"


def test_import_preserves_required_identity_fields(tmp_path):
    controlled = tmp_path / "controlled_results.jsonl"
    _write_jsonl(controlled, [_controlled_result()])

    records, _ = import_controlled_results(controlled_results_path=controlled, seed=42)

    record = records[0]
    assert record["safe_queue_id"] == "seed_quality_safe_queue_0009"
    assert record["queue_id"] == "controlled_simulation_queue_0009"
    assert record["source_alpha_id"] == "baseline_alpha"
    assert record["expression"] == "ts_rank(mdl140_qes_sinc_comp, 20)"
    assert record["alpha_id"] == "variant_alpha"
    assert "metrics" in record
    assert "error_message" in record
    assert "raw_result_summary" in record


def test_import_requires_core_metrics_for_completed_status(tmp_path):
    controlled = tmp_path / "controlled_results.jsonl"
    _write_jsonl(
        controlled,
        [
            _controlled_result(
                sharpe=None,
                fitness=None,
                returns=None,
                turnover=None,
                drawdown=None,
                margin=None,
                long_count=1100,
                short_count=1090,
                raw_result_summary="succeeded_without_performance_metrics",
            )
        ],
    )

    records, summary = import_controlled_results(controlled_results_path=controlled, seed=42)

    assert summary["completed_count"] == 0
    assert summary["insufficient_count"] == 1
    assert records[0]["result_status"] == "insufficient"
    assert records[0]["raw_result_summary"] == {"raw_value": "succeeded_without_performance_metrics"}


def test_compare_classifies_worse_negative_completed_as_reject(tmp_path):
    results = tmp_path / "seed_quality_results.jsonl"
    quality = tmp_path / "ra_quality_scores.jsonl"
    records, _ = import_controlled_results(controlled_results_path=_controlled_fixture(tmp_path), seed=42)
    write_jsonl(results, records)
    _write_jsonl(
        quality,
        [
            {
                "alpha_id": "baseline_alpha",
                "expression": "ts_rank(mdl140_qes_sinc_comp, 10)",
                "sharpe": 0.55,
                "fitness": 0.11,
                "returns": 0.0318,
                "turnover": 0.806,
                "drawdown": 0.12,
                "margin": 0.0001,
            }
        ],
    )

    report = compare_controlled_results(results_path=results, quality_path=quality, seed=42)

    completed = next(item for item in report["comparisons"] if item["safe_queue_id"] == "seed_quality_safe_queue_0009")
    assert report["completed_count"] == 1
    assert report["worse_count"] == 1
    assert completed["classification"] == "worse"
    assert completed["recommendation"] == "reject"
    assert completed["reject_reasons"] == ["negative_sharpe_and_fitness"]
    assert report["reject_list"][0]["expression"] == "ts_rank(mdl140_qes_sinc_comp, 20)"


def test_compare_timeout_is_retry_once_not_zero_quality(tmp_path):
    results = tmp_path / "seed_quality_results.jsonl"
    quality = tmp_path / "ra_quality_scores.jsonl"
    records, _ = import_controlled_results(controlled_results_path=_controlled_fixture(tmp_path), seed=42)
    write_jsonl(results, records)
    _write_jsonl(quality, [{"alpha_id": "timeout_alpha", "sharpe": 0.45, "fitness": 0.21}])

    report = compare_controlled_results(results_path=results, quality_path=quality, seed=42)

    timeout = next(item for item in report["comparisons"] if item["safe_queue_id"] == "seed_quality_safe_queue_0005")
    assert timeout["classification"] == "failed_timeout_retry_once"
    assert timeout["recommendation"] == "retry_once"
    assert timeout["variant"]["sharpe"] is None
    assert timeout["variant"]["fitness"] is None
    assert report["timeout_count"] == 1
    assert report["retry_count"] == 1
    assert report["retry_recommendations"][0]["retry_limit"] == 1


def test_compare_missing_baseline_is_insufficient(tmp_path):
    controlled = tmp_path / "controlled_results.jsonl"
    results = tmp_path / "seed_quality_results.jsonl"
    quality = tmp_path / "ra_quality_scores.jsonl"
    _write_jsonl(controlled, [_controlled_result(source_alpha_id="missing_baseline")])
    records, _ = import_controlled_results(controlled_results_path=controlled, seed=42)
    write_jsonl(results, records)
    _write_jsonl(quality, [])

    report = compare_controlled_results(results_path=results, quality_path=quality, seed=42)

    assert report["insufficient_count"] == 1
    assert report["comparisons"][0]["classification"] == "insufficient"
    assert "missing_baseline_for_source_alpha_id" in report["comparisons"][0]["classification_reasons"]


def test_markdown_and_json_outputs_written(tmp_path):
    controlled = _controlled_fixture(tmp_path)
    results = tmp_path / "seed_quality_results.jsonl"
    quality = tmp_path / "ra_quality_scores.jsonl"
    out_json = tmp_path / "report.json"
    out_md = tmp_path / "summary.md"
    records, _ = import_controlled_results(controlled_results_path=controlled, seed=42)
    write_jsonl(results, records)
    _write_jsonl(quality, [{"alpha_id": "baseline_alpha", "sharpe": 0.55, "fitness": 0.11}])

    report = compare_controlled_results(results_path=results, quality_path=quality, seed=42)
    write_json(out_json, report)
    write_text(out_md, render_markdown(report))

    assert json.loads(out_json.read_text(encoding="utf-8"))["generated_at"] == "1970-01-01T00:00:00+00:00"
    markdown = out_md.read_text(encoding="utf-8")
    assert "# Seed Quality Controlled Comparison Summary" in markdown
    assert "retry_once" in markdown


def test_cli_import_and_compare_write_outputs(tmp_path):
    controlled = _controlled_fixture(tmp_path)
    results = tmp_path / "seed_quality_results.jsonl"
    quality = tmp_path / "ra_quality_scores.jsonl"
    out_json = tmp_path / "report.json"
    out_md = tmp_path / "summary.md"
    _write_jsonl(quality, [{"alpha_id": "baseline_alpha", "sharpe": 0.55, "fitness": 0.11}])

    subprocess.run(
        [
            sys.executable,
            "generation_two/tools/import_controlled_seed_quality_results.py",
            "--controlled-results",
            str(controlled),
            "--out",
            str(results),
            "--seed",
            "42",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    completed = subprocess.run(
        [
            sys.executable,
            "generation_two/tools/compare_controlled_seed_quality_results.py",
            "--results",
            str(results),
            "--quality",
            str(quality),
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
            "--seed",
            "42",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "Completed rows: 1" in completed.stdout
    assert out_json.exists()
    assert out_md.exists()


def test_tools_do_not_import_api_db_or_runtime_generation_paths():
    for path in (
        Path("generation_two/tools/import_controlled_seed_quality_results.py"),
        Path("generation_two/tools/compare_controlled_seed_quality_results.py"),
    ):
        source = path.read_text(encoding="utf-8")
        forbidden = [
            "requests",
            "SimulatorTester",
            "submit_simulation",
            "monitor_simulation",
            "sqlite3",
            "backtest_storage",
            "generation_two_backtests.db",
            "template_generator",
            "enhanced_template_generator_v3",
            "gui",
        ]
        for token in forbidden:
            assert token not in source


def _controlled_fixture(tmp_path):
    controlled = tmp_path / "controlled_results.jsonl"
    _write_jsonl(controlled, [_timeout_result(), _controlled_result()])
    return controlled
