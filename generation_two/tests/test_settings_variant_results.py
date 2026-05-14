import json
from pathlib import Path
import subprocess
import sys

from generation_two.tools.build_settings_variant_result_template import (
    build_result_template,
    write_jsonl as write_template_jsonl,
)
from generation_two.tools.compare_settings_variant_results import (
    compare_record,
    compare_results,
    render_markdown,
    write_json,
    write_text,
)


def _write_jsonl(path, records):
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")


def _queue_record(**overrides):
    record = {
        "queue_id": "queue_0001",
        "alpha_id": "alpha_1",
        "source_run_plan_id": "run_1",
        "expression": "rank(close)",
        "template": "rank(close)",
        "current_settings": {"decay": 0, "neutralization": "INDUSTRY"},
        "proposed_settings": {"decay": 5, "neutralization": "SECTOR"},
        "quality_score": 0.5,
        "risk_score": 0.4,
        "expected_effect": "settings variant",
    }
    record.update(overrides)
    return record


def _quality_record(**overrides):
    record = {
        "alpha_id": "alpha_1",
        "quality_score": 0.5,
        "risk_score": 0.4,
        "sharpe": 0.7,
        "fitness": 0.3,
        "returns": 0.02,
        "turnover": 0.2,
    }
    record.update(overrides)
    return record


def _result_row(**overrides):
    record = {
        "queue_id": "queue_0001",
        "alpha_id": "alpha_1",
        "source_run_plan_id": "run_1",
        "proposed_settings": {"decay": 5, "neutralization": "SECTOR"},
        "baseline_sharpe": 0.7,
        "baseline_fitness": 0.3,
        "baseline_returns": 0.02,
        "baseline_turnover": 0.2,
        "variant_sharpe": None,
        "variant_fitness": None,
        "variant_returns": None,
        "variant_turnover": None,
        "variant_drawdown": None,
        "variant_margin": None,
        "variant_long_count": None,
        "variant_short_count": None,
        "variant_status": "pending_manual_entry",
    }
    record.update(overrides)
    return record


def test_template_generated_from_queue(tmp_path):
    queue = tmp_path / "queue.jsonl"
    quality = tmp_path / "quality.jsonl"
    _write_jsonl(queue, [_queue_record()])
    _write_jsonl(quality, [_quality_record()])

    rows, example_rows, summary = build_result_template(queue_path=queue, quality_path=quality, seed=42)

    assert summary["template_row_count"] == 1
    assert rows[0]["queue_id"] == "queue_0001"
    assert rows[0]["baseline_sharpe"] == 0.7
    assert rows[0]["variant_sharpe"] is None
    assert rows[0]["created_at"] == "1970-01-01T00:00:00+00:00"
    assert example_rows[0]["manual_notes"]


def test_missing_queue_handled_safely(tmp_path):
    queue = tmp_path / "missing.jsonl"
    quality = tmp_path / "quality.jsonl"
    _write_jsonl(quality, [])

    rows, _, summary = build_result_template(queue_path=queue, quality_path=quality, seed=42)

    assert rows == []
    assert summary["input_file_status"]["queue"]["status"] == "missing"


def test_pending_rows_do_not_count_as_improved(tmp_path):
    results = tmp_path / "results.jsonl"
    _write_jsonl(results, [_result_row()])

    report = compare_results(results_path=results, seed=42)

    assert report["completed_rows"] == 0
    assert report["improved_count"] == 0
    assert report["insufficient_count"] == 1


def test_filled_row_with_better_sharpe_and_fitness_classified_improved():
    comparison = compare_record(
        _result_row(
            variant_sharpe=0.9,
            variant_fitness=0.5,
            variant_returns=0.03,
            variant_turnover=0.18,
            variant_drawdown=0.04,
        )
    )

    assert comparison["classification"] == "improved"
    assert comparison["improvement_flags"]["sharpe_improved"] is True
    assert comparison["improvement_flags"]["fitness_improved"] is True


def test_worse_row_classified_worse():
    comparison = compare_record(
        _result_row(
            variant_sharpe=0.2,
            variant_fitness=0.1,
            variant_returns=0.01,
            variant_turnover=0.9,
            variant_drawdown=0.4,
        )
    )

    assert comparison["classification"] == "worse"


def test_missing_baseline_handled_safely():
    comparison = compare_record(_result_row(baseline_sharpe=None, baseline_fitness=None, variant_sharpe=1.0, variant_fitness=0.6))

    assert comparison["classification"] == "insufficient_data"
    assert "missing_baseline_sharpe_and_fitness" in comparison["classification_reasons"]


def test_valid_json_and_markdown_outputs(tmp_path):
    results = tmp_path / "results.jsonl"
    out_json = tmp_path / "report.json"
    out_md = tmp_path / "summary.md"
    _write_jsonl(results, [_result_row(variant_sharpe=0.9, variant_fitness=0.5, variant_returns=0.03, variant_turnover=0.2, variant_drawdown=0.04)])

    report = compare_results(results_path=results, seed=42)
    write_json(out_json, report)
    write_text(out_md, render_markdown(report))

    decoded = json.loads(out_json.read_text(encoding="utf-8"))
    assert decoded["improved_count"] == 1
    assert "# Settings Variant Comparison Summary" in out_md.read_text(encoding="utf-8")


def test_deterministic_output_with_seed(tmp_path):
    queue = tmp_path / "queue.jsonl"
    quality = tmp_path / "quality.jsonl"
    results = tmp_path / "results.jsonl"
    _write_jsonl(queue, [_queue_record()])
    _write_jsonl(quality, [_quality_record()])
    _write_jsonl(results, [_result_row()])

    first_rows, _, first_summary = build_result_template(queue_path=queue, quality_path=quality, seed=42)
    second_rows, _, second_summary = build_result_template(queue_path=queue, quality_path=quality, seed=42)
    first_report = compare_results(results_path=results, seed=42)
    second_report = compare_results(results_path=results, seed=42)

    assert first_rows == second_rows
    assert first_summary == second_summary
    assert first_report == second_report
    assert first_report["generated_at"] == "1970-01-01T00:00:00+00:00"


def test_template_cli_writes_jsonl(tmp_path):
    queue = tmp_path / "queue.jsonl"
    quality = tmp_path / "quality.jsonl"
    out = tmp_path / "template.jsonl"
    example_out = tmp_path / "example.jsonl"
    _write_jsonl(queue, [_queue_record()])
    _write_jsonl(quality, [_quality_record()])
    command = [
        sys.executable,
        "generation_two/tools/build_settings_variant_result_template.py",
        "--queue",
        str(queue),
        "--quality",
        str(quality),
        "--out",
        str(out),
        "--example-out",
        str(example_out),
        "--seed",
        "42",
    ]

    result = subprocess.run(command, check=True, capture_output=True, text=True)

    assert "Template row count: 1" in result.stdout
    assert json.loads(out.read_text(encoding="utf-8").splitlines()[0])["created_at"] == "1970-01-01T00:00:00+00:00"
    assert example_out.exists()


def test_comparator_cli_writes_outputs(tmp_path):
    results = tmp_path / "results.jsonl"
    out_json = tmp_path / "report.json"
    out_md = tmp_path / "summary.md"
    _write_jsonl(results, [_result_row()])
    command = [
        sys.executable,
        "generation_two/tools/compare_settings_variant_results.py",
        "--results",
        str(results),
        "--out-json",
        str(out_json),
        "--out-md",
        str(out_md),
        "--seed",
        "42",
    ]

    result = subprocess.run(command, check=True, capture_output=True, text=True)

    assert "Total rows: 1" in result.stdout
    assert json.loads(out_json.read_text(encoding="utf-8"))["insufficient_count"] == 1
    assert out_md.exists()


def test_write_template_jsonl_is_valid(tmp_path):
    out = tmp_path / "template.jsonl"
    rows = [_result_row()]

    write_template_jsonl(out, rows)

    assert [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()] == rows
