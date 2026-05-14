import json
from pathlib import Path
import subprocess
import sys

from generation_two.tools.build_settings_variant_evidence import (
    build_settings_variant_evidence,
    render_markdown,
    safe_read_json,
    safe_read_jsonl,
)


def _write_jsonl(path, records, extra_lines=None):
    lines = [json.dumps(record) for record in records]
    if extra_lines:
        lines.extend(extra_lines)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _result_row(**overrides):
    record = {
        "queue_id": "settings_variant_manual_queue_0011",
        "alpha_id": "WjNQmjPd",
        "source_run_plan_id": "settings_variant_run_0013",
        "expression": "ts_delta(anl10_cpsfq1_smart_ests_v0_2372, 5)",
        "baseline_sharpe": 0.4,
        "baseline_fitness": 0.09,
        "baseline_returns": 0.0288,
        "baseline_turnover": 0.5477,
        "proposed_settings": {
            "decay": 5,
            "neutralization": "SECTOR",
            "pasteurization": "Off",
            "truncation": 0.01,
        },
        "variant_sharpe": 0.51,
        "variant_fitness": 0.15,
        "variant_returns": 0.032,
        "variant_turnover": 0.3623,
        "variant_drawdown": 0.1466,
        "variant_status": "completed",
        "manual_notes": "manual WQ simulation completed",
    }
    record.update(overrides)
    return record


def _comparison_report():
    return {
        "total_rows": 4,
        "completed_rows": 3,
        "improved_count": 1,
        "mixed_count": 1,
        "worse_count": 1,
        "insufficient_count": 1,
        "best_variants": [
            {
                "queue_id": "settings_variant_manual_queue_0011",
                "alpha_id": "WjNQmjPd",
                "source_run_plan_id": "settings_variant_run_0013",
                "classification": "improved",
                "variant_sharpe": 0.51,
                "variant_fitness": 0.15,
                "proposed_settings": {
                    "decay": 5,
                    "neutralization": "SECTOR",
                    "pasteurization": "Off",
                    "truncation": 0.01,
                },
            }
        ],
        "settings_patterns_that_helped": [
            {
                "settings_pattern": "decay=5; neutralization=SECTOR; pasteurization=Off; truncation=0.01",
                "improved_count": 1,
            }
        ],
        "comparisons": [
            {
                "queue_id": "settings_variant_manual_queue_0011",
                "alpha_id": "WjNQmjPd",
                "source_run_plan_id": "settings_variant_run_0013",
                "classification": "improved",
                "is_completed": True,
                "proposed_settings": {
                    "decay": 5,
                    "neutralization": "SECTOR",
                    "pasteurization": "Off",
                    "truncation": 0.01,
                },
                "baseline": {"sharpe": 0.4, "fitness": 0.09},
                "variant": {"sharpe": 0.51, "fitness": 0.15},
            },
            {
                "queue_id": "settings_variant_manual_queue_0012",
                "alpha_id": "WjNQmjPd",
                "source_run_plan_id": "settings_variant_run_0014",
                "classification": "mixed",
                "is_completed": True,
                "proposed_settings": {
                    "decay": 10,
                    "neutralization": "SECTOR",
                    "pasteurization": "Off",
                    "truncation": 0.01,
                },
                "baseline": {"sharpe": 0.4, "fitness": 0.09},
                "variant": {"sharpe": 0.41, "fitness": 0.13},
            },
            {
                "queue_id": "settings_variant_manual_queue_0013",
                "alpha_id": "xAeAjYkg",
                "source_run_plan_id": "settings_variant_run_0005",
                "classification": "worse",
                "is_completed": True,
                "proposed_settings": {
                    "decay": 5,
                    "neutralization": "MARKET",
                    "pasteurization": "Off",
                    "truncation": 0.05,
                },
                "baseline": {"sharpe": 0.6, "fitness": 0.12},
                "variant": {"sharpe": 0.23, "fitness": 0.04},
            },
            {
                "queue_id": "settings_variant_manual_queue_0009",
                "alpha_id": "Vk2rEXAA",
                "source_run_plan_id": "settings_variant_run_0001",
                "classification": "insufficient_data",
                "is_completed": False,
                "manual_notes": "known invalid field in current WQ environment: fnd44_cashflow_accruals",
                "proposed_settings": {
                    "decay": 10,
                    "neutralization": "SECTOR",
                    "pasteurization": "Off",
                    "truncation": 0.01,
                },
                "baseline": {"sharpe": 0.75, "fitness": 0.25},
                "variant": {"sharpe": None, "fitness": None},
            },
        ],
    }


def _write_fixture(tmp_path):
    results = tmp_path / "results.jsonl"
    comparison = tmp_path / "comparison.json"
    _write_jsonl(
        results,
        [
            _result_row(),
            _result_row(
                queue_id="settings_variant_manual_queue_0012",
                source_run_plan_id="settings_variant_run_0014",
                variant_sharpe=0.41,
                variant_fitness=0.13,
                variant_returns=0.0261,
                proposed_settings={
                    "decay": 10,
                    "neutralization": "SECTOR",
                    "pasteurization": "Off",
                    "truncation": 0.01,
                },
            ),
            _result_row(
                queue_id="settings_variant_manual_queue_0013",
                alpha_id="xAeAjYkg",
                source_run_plan_id="settings_variant_run_0005",
                expression="ts_zscore(anl10_cpsfq1_smart_ests_v0_2372, 10)",
                baseline_sharpe=0.6,
                baseline_fitness=0.12,
                variant_sharpe=0.23,
                variant_fitness=0.04,
                proposed_settings={
                    "decay": 5,
                    "neutralization": "MARKET",
                    "pasteurization": "Off",
                    "truncation": 0.05,
                },
            ),
            _result_row(
                queue_id="settings_variant_manual_queue_0009",
                alpha_id="Vk2rEXAA",
                source_run_plan_id="settings_variant_run_0001",
                expression="rank(ts_mean(fnd44_cashflow_accruals, 10))",
                baseline_sharpe=0.75,
                baseline_fitness=0.25,
                variant_sharpe=None,
                variant_fitness=None,
                variant_returns=None,
                variant_turnover=None,
                variant_drawdown=None,
                variant_status="failed",
                manual_notes="known invalid field in current WQ environment: fnd44_cashflow_accruals",
                proposed_settings={
                    "decay": 10,
                    "neutralization": "SECTOR",
                    "pasteurization": "Off",
                    "truncation": 0.01,
                },
            ),
        ],
    )
    comparison.write_text(json.dumps(_comparison_report()), encoding="utf-8")
    return results, comparison


def test_evidence_marks_weak_and_mostly_unsuccessful(tmp_path):
    results, comparison = _write_fixture(tmp_path)

    evidence = build_settings_variant_evidence(results_path=results, comparison_path=comparison, seed=42)

    assert evidence["generated_at"] == "1970-01-01T00:00:00+00:00"
    assert evidence["experiment_status"] == "weak"
    assert evidence["overall_verdict"] == "mostly_unsuccessful"
    assert evidence["counts"]["improved_count"] == 1
    assert evidence["generation_policy_recommendations"]["scale_settings_variants"] is False
    assert evidence["generation_policy_recommendations"]["enable_step12_generation_integration"] is False


def test_best_variant_is_observe_or_light_mutation_only(tmp_path):
    results, comparison = _write_fixture(tmp_path)

    evidence = build_settings_variant_evidence(results_path=results, comparison_path=comparison, seed=42)

    assert evidence["best_variants"][0]["queue_id"] == "settings_variant_manual_queue_0011"
    assert evidence["best_variants"][0]["alpha_id"] == "WjNQmjPd"
    assert evidence["best_variants"][0]["recommended_action"] == "observe_or_light_mutation"
    assert evidence["generation_policy_recommendations"]["retain_queue_ids"] == ["settings_variant_manual_queue_0011"]


def test_invalid_fields_are_extracted_from_manual_notes(tmp_path):
    results, comparison = _write_fixture(tmp_path)

    evidence = build_settings_variant_evidence(results_path=results, comparison_path=comparison, seed=42)

    assert evidence["invalid_fields"][0]["field"] == "fnd44_cashflow_accruals"
    assert evidence["generation_policy_recommendations"]["avoid_invalid_fields"] == ["fnd44_cashflow_accruals"]


def test_keep_and_reject_patterns_are_structured(tmp_path):
    results, comparison = _write_fixture(tmp_path)

    evidence = build_settings_variant_evidence(results_path=results, comparison_path=comparison, seed=42)

    assert evidence["keep_patterns"][0]["settings_pattern"] == "decay=5; neutralization=SECTOR; pasteurization=Off; truncation=0.01"
    assert evidence["keep_patterns"][0]["support_level"] == "weak_single_variant"
    assert any(item["settings_pattern"] == "decay=5; neutralization=MARKET; pasteurization=Off; truncation=0.05" for item in evidence["reject_patterns"])


def test_markdown_contains_required_conservative_statements(tmp_path):
    results, comparison = _write_fixture(tmp_path)
    evidence = build_settings_variant_evidence(results_path=results, comparison_path=comparison, seed=42)

    markdown = render_markdown(evidence)

    assert "This settings experiment was mostly unsuccessful" in markdown
    assert "Only settings_variant_manual_queue_0011 should be retained" in markdown
    assert "Do not submit automatically" in markdown
    assert "Do not scale settings variants yet" in markdown
    assert "correlation proxy / seed quality improvement" in markdown


def test_missing_inputs_handled_safely(tmp_path):
    missing_results = tmp_path / "missing.jsonl"
    missing_comparison = tmp_path / "missing.json"

    evidence = build_settings_variant_evidence(results_path=missing_results, comparison_path=missing_comparison, seed=42)

    assert evidence["experiment_status"] == "insufficient"
    assert evidence["input_file_status"]["results"]["status"] == "missing"
    assert evidence["input_file_status"]["comparison"]["status"] == "missing"


def test_malformed_lines_are_skipped_safely(tmp_path):
    results = tmp_path / "results.jsonl"
    _write_jsonl(results, [_result_row()], extra_lines=["{bad"])

    records, status = safe_read_jsonl(results)

    assert len(records) == 1
    assert status["malformed_lines"] == 1
    assert status["skipped_lines"] == 1


def test_malformed_comparison_json_is_safe(tmp_path):
    comparison = tmp_path / "bad.json"
    comparison.write_text("{bad", encoding="utf-8")

    payload, status = safe_read_json(comparison)

    assert payload is None
    assert status["status"] == "malformed"
    assert "error" in status


def test_cli_writes_json_and_summary(tmp_path):
    results, comparison = _write_fixture(tmp_path)
    out = tmp_path / "settings_variant_evidence.json"
    summary_out = tmp_path / "settings_variant_evidence_summary.md"
    command = [
        sys.executable,
        "generation_two/tools/build_settings_variant_evidence.py",
        "--results",
        str(results),
        "--comparison",
        str(comparison),
        "--out",
        str(out),
        "--summary-out",
        str(summary_out),
        "--seed",
        "42",
    ]

    result = subprocess.run(command, check=True, capture_output=True, text=True)

    assert "Experiment status: weak" in result.stdout
    evidence = json.loads(out.read_text(encoding="utf-8"))
    assert evidence["evidence_version"] == "settings_variant_experiment_evidence_v1"
    assert "# Settings Variant Experiment Evidence" in summary_out.read_text(encoding="utf-8")


def test_no_runtime_generation_files_modified(tmp_path):
    runtime_files = [
        Path("generation_two/core/template_validator.py"),
        Path("generation_two/core/simulator_tester.py"),
        Path("generation_two/core/result_aware_generation.py"),
        Path("generation_two/tools/build_generation_policy.py"),
        Path("generation_two/tools/build_research_state_report.py"),
    ]
    before = {path: path.stat().st_mtime_ns for path in runtime_files}
    results, comparison = _write_fixture(tmp_path)

    build_settings_variant_evidence(results_path=results, comparison_path=comparison, seed=42)

    after = {path: path.stat().st_mtime_ns for path in runtime_files}
    assert after == before
