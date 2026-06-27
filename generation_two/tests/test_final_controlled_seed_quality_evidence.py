import json
from pathlib import Path
import subprocess
import sys

from generation_two.tools.build_final_controlled_seed_quality_evidence import (
    build_final_controlled_seed_quality_evidence,
    normalize_attempt,
    render_markdown,
    safe_read_json,
    safe_read_jsonl,
)


def _write_json(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_jsonl(path, records, extra_lines=None):
    lines = [json.dumps(record) for record in records]
    if extra_lines:
        lines.extend(extra_lines)
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _completed_result(**overrides):
    record = {
        "safe_queue_id": "seed_quality_safe_queue_0009",
        "queue_id": "controlled_simulation_queue_0009",
        "source_alpha_id": "ZYjY8Zn3",
        "expression": "ts_rank(mdl140_qes_sinc_comp, 20)",
        "alpha_id": "kqnaP3dd",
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


def _timeout_result(safe_queue_id, source_alpha_id, expression, **overrides):
    suffix = safe_queue_id.rsplit("_", 1)[-1]
    record = {
        "safe_queue_id": safe_queue_id,
        "queue_id": f"controlled_simulation_queue_{suffix}",
        "source_alpha_id": source_alpha_id,
        "expression": expression,
        "alpha_id": "",
        "simulation_status": "simulation_failed",
        "sharpe": 0.0,
        "fitness": 0.0,
        "returns": 0.0,
        "turnover": 0.0,
        "drawdown": 0.0,
        "margin": 0.0,
        "long_count": 0,
        "short_count": 0,
        "error_message": "simulation_stale_timeout",
        "raw_result_summary": {
            "success": False,
            "error_classification": "simulation_stale_timeout",
            "has_checks": False,
        },
        "submitted_alpha": False,
        "auto_submit_allowed": False,
    }
    record.update(overrides)
    return record


def _comparison_report():
    return {
        "comparisons": [
            {
                "safe_queue_id": "seed_quality_safe_queue_0005",
                "source_alpha_id": "1Yob19gz",
                "classification": "failed_timeout_retry_once",
                "classification_reasons": ["simulation_stale_timeout_retry_once"],
                "recommendation": "retry_once",
                "baseline": {"sharpe": 0.45, "fitness": 0.21},
                "variant": {"sharpe": None, "fitness": None},
            },
            {
                "safe_queue_id": "seed_quality_safe_queue_0009",
                "source_alpha_id": "ZYjY8Zn3",
                "alpha_id": "kqnaP3dd",
                "classification": "worse",
                "classification_reasons": ["sharpe_and_fitness_worse"],
                "recommendation": "reject",
                "reject_reasons": ["negative_sharpe_and_fitness"],
                "baseline": {"sharpe": 0.55, "fitness": 0.11},
                "variant": {"sharpe": -0.33, "fitness": -0.06},
            },
            {
                "safe_queue_id": "seed_quality_safe_queue_0013",
                "source_alpha_id": "Grn1P8J3",
                "classification": "failed_timeout_retry_once",
                "classification_reasons": ["simulation_stale_timeout_retry_once"],
                "recommendation": "retry_once",
            },
            {
                "safe_queue_id": "seed_quality_safe_queue_0017",
                "source_alpha_id": "blNZ7WEZ",
                "classification": "failed_timeout_retry_once",
                "classification_reasons": ["simulation_stale_timeout_retry_once"],
                "recommendation": "retry_once",
            },
        ]
    }


def _write_fixture(tmp_path):
    selected = tmp_path / "controlled_simulation_results_selected.jsonl"
    retry = tmp_path / "controlled_simulation_results_retry_once.jsonl"
    comparison = tmp_path / "seed_quality_controlled_comparison_report.json"
    _write_jsonl(
        selected,
        [
            _timeout_result("seed_quality_safe_queue_0005", "1Yob19gz", "ts_min(mdl140_qes_sinc_neut, 10)"),
            _completed_result(),
            _timeout_result("seed_quality_safe_queue_0013", "Grn1P8J3", "ts_zscore(anl10_cpsnormal_increase_fy1, 50)"),
            _timeout_result("seed_quality_safe_queue_0017", "blNZ7WEZ", "ts_rank(mdl140_qes_sinc_comp, 10)"),
        ],
    )
    _write_jsonl(
        retry,
        [
            _timeout_result("seed_quality_safe_queue_0005", "1Yob19gz", "ts_min(mdl140_qes_sinc_neut, 10)"),
            _timeout_result("seed_quality_safe_queue_0013", "Grn1P8J3", "ts_zscore(anl10_cpsnormal_increase_fy1, 50)"),
            _timeout_result("seed_quality_safe_queue_0017", "blNZ7WEZ", "ts_rank(mdl140_qes_sinc_comp, 10)"),
        ],
    )
    _write_json(comparison, _comparison_report())
    return selected, retry, comparison


def test_final_evidence_classifies_required_rows(tmp_path):
    selected, retry, comparison = _write_fixture(tmp_path)

    evidence = build_final_controlled_seed_quality_evidence(
        selected_results_path=selected,
        retry_results_path=retry,
        comparison_path=comparison,
        seed=42,
    )

    by_id = {item["safe_queue_id"]: item for item in evidence["safe_queue_evidence"]}
    assert evidence["generated_at"] == "1970-01-01T00:00:00+00:00"
    assert by_id["seed_quality_safe_queue_0009"]["final_status"] == "reject_completed_worse"
    assert by_id["seed_quality_safe_queue_0009"]["reason"] == "negative_sharpe_and_fitness"
    for safe_queue_id in (
        "seed_quality_safe_queue_0005",
        "seed_quality_safe_queue_0013",
        "seed_quality_safe_queue_0017",
    ):
        assert by_id[safe_queue_id]["final_status"] == "failed_timeout_final"
        assert by_id[safe_queue_id]["reason"] == "timeout_after_retry_once"
        assert by_id[safe_queue_id]["attempt_count"] == 2


def test_timeout_zero_metrics_are_not_real_metrics(tmp_path):
    selected, retry, comparison = _write_fixture(tmp_path)

    evidence = build_final_controlled_seed_quality_evidence(
        selected_results_path=selected,
        retry_results_path=retry,
        comparison_path=comparison,
        seed=42,
    )

    timeout = next(item for item in evidence["safe_queue_evidence"] if item["safe_queue_id"] == "seed_quality_safe_queue_0005")
    assert timeout["attempts"][0]["metrics"]["sharpe"] is None
    assert timeout["attempts"][0]["metrics"]["fitness"] is None
    assert timeout["attempts"][1]["metrics"]["returns"] is None


def test_summary_counts_and_lists(tmp_path):
    selected, retry, comparison = _write_fixture(tmp_path)

    evidence = build_final_controlled_seed_quality_evidence(
        selected_results_path=selected,
        retry_results_path=retry,
        comparison_path=comparison,
        seed=42,
    )

    assert evidence["counts"] == {
        "total_safe_queue_ids": 4,
        "completed_count": 1,
        "improved_count": 0,
        "worse_count": 1,
        "final_timeout_count": 3,
        "reject_count": 1,
        "keep_count": 0,
    }
    assert [item["safe_queue_id"] for item in evidence["reject_list"]] == ["seed_quality_safe_queue_0009"]
    assert [item["safe_queue_id"] for item in evidence["timeout_final_list"]] == [
        "seed_quality_safe_queue_0005",
        "seed_quality_safe_queue_0013",
        "seed_quality_safe_queue_0017",
    ]


def test_recommendation_contains_required_conservative_actions(tmp_path):
    selected, retry, comparison = _write_fixture(tmp_path)

    evidence = build_final_controlled_seed_quality_evidence(
        selected_results_path=selected,
        retry_results_path=retry,
        comparison_path=comparison,
        seed=42,
    )

    recommendation = evidence["recommendation"]
    assert recommendation["decision"] == "do_not_scale_seed_quality_batch"
    assert recommendation["next_recommended_action"] == "semantic_validator_and_new_candidate_pool"
    assert "reject mdl140_qes_sinc_comp ts_rank variants from this batch" in recommendation["actions"]
    assert "pause A1go6jEd semantic-risk group" in recommendation["actions"]
    assert "do not retry timeout rows again automatically" in recommendation["actions"]
    assert "controlled runner works technically, but evidence quality is weak" in recommendation["actions"]
    assert recommendation["auto_submission_allowed"] is False
    assert recommendation["auto_retry_timeout_rows"] is False


def test_markdown_summary_contains_final_counts_and_next_action(tmp_path):
    selected, retry, comparison = _write_fixture(tmp_path)
    evidence = build_final_controlled_seed_quality_evidence(
        selected_results_path=selected,
        retry_results_path=retry,
        comparison_path=comparison,
        seed=42,
    )

    markdown = render_markdown(evidence)

    assert "# Final Controlled Seed Quality Evidence" in markdown
    assert "total_safe_queue_ids: 4" in markdown
    assert "seed_quality_safe_queue_0009" in markdown
    assert "seed_quality_safe_queue_0017" in markdown
    assert "semantic_validator_and_new_candidate_pool" in markdown


def test_safe_readers_skip_malformed_inputs(tmp_path):
    jsonl_path = tmp_path / "bad.jsonl"
    json_path = tmp_path / "bad.json"
    jsonl_path.write_text('{"ok": 1}\n{bad\n[]\n', encoding="utf-8")
    json_path.write_text("{bad", encoding="utf-8")

    records, jsonl_status = safe_read_jsonl(jsonl_path)
    payload, json_status = safe_read_json(json_path)

    assert records == [{"ok": 1, "_source_line_number": 1}]
    assert jsonl_status["malformed_lines"] == 2
    assert payload is None
    assert json_status["status"] == "malformed"


def test_normalize_attempt_preserves_completed_metrics():
    attempt = normalize_attempt(_completed_result(), run_label="first_selected_run", attempt_index=1)

    assert attempt["result_status"] == "completed"
    assert attempt["metrics"]["sharpe"] == -0.33
    assert attempt["metrics"]["fitness"] == -0.06
    assert attempt["is_timeout"] is False


def test_cli_writes_json_and_markdown(tmp_path):
    selected, retry, comparison = _write_fixture(tmp_path)
    out_json = tmp_path / "final_controlled_seed_quality_evidence.json"
    out_md = tmp_path / "final_controlled_seed_quality_evidence_summary.md"

    result = subprocess.run(
        [
            sys.executable,
            "generation_two/tools/build_final_controlled_seed_quality_evidence.py",
            "--selected-results",
            str(selected),
            "--retry-results",
            str(retry),
            "--comparison",
            str(comparison),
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

    assert "Total safe_queue_ids: 4" in result.stdout
    assert "Next recommended action: semantic_validator_and_new_candidate_pool" in result.stdout
    assert json.loads(out_json.read_text(encoding="utf-8"))["counts"]["final_timeout_count"] == 3
    assert "# Final Controlled Seed Quality Evidence" in out_md.read_text(encoding="utf-8")


def test_tool_does_not_import_api_db_or_runtime_generation_paths():
    source = Path("generation_two/tools/build_final_controlled_seed_quality_evidence.py").read_text(encoding="utf-8")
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
